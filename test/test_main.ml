(* Run the real executable in isolated working directories so these tests do not
   depend on, or modify, the user's data/sample.csv. Dune passes the executable
   path as the first argument. *)
let executable =
  let path = Sys.argv.(1) in
  if Filename.is_relative path then Filename.concat (Sys.getcwd ()) path
  else path

type result = {
  status : Unix.process_status;
  stdout : string;
  stderr : string;
}

let read_file path =
  let channel = open_in_bin path in
  Fun.protect
    ~finally:(fun () -> close_in_noerr channel)
    (fun () -> really_input_string channel (in_channel_length channel))

let write_file path contents =
  let channel = open_out_bin path in
  Fun.protect
    ~finally:(fun () -> close_out_noerr channel)
    (fun () -> output_string channel contents)

let rec remove_tree path =
  if Sys.is_directory path then begin
    Array.iter
      (fun name -> remove_tree (Filename.concat path name))
      (Sys.readdir path);
    Unix.rmdir path
  end
  else Sys.remove path

let with_fixture ?csv test =
  let directory = Filename.temp_file "test_main_" "" in
  Sys.remove directory;
  Unix.mkdir directory 0o700;
  let previous_directory = Sys.getcwd () in
  Fun.protect
    ~finally:(fun () ->
      Sys.chdir previous_directory;
      remove_tree directory)
    (fun () ->
      Sys.chdir directory;
      Unix.mkdir "data" 0o700;
      Option.iter (write_file "data/sample.csv") csv;
      test ())

let run ?(input = "") arguments =
  write_file "stdin" input;
  let stdin = open_in_bin "stdin" in
  let stdout = open_out_bin "stdout" in
  let stderr = open_out_bin "stderr" in
  Fun.protect
    ~finally:(fun () ->
      close_in_noerr stdin;
      close_out_noerr stdout;
      close_out_noerr stderr)
    (fun () ->
      let pid =
        Unix.create_process executable
          (Array.of_list (executable :: arguments))
          (Unix.descr_of_in_channel stdin)
          (Unix.descr_of_out_channel stdout)
          (Unix.descr_of_out_channel stderr)
      in
      let _, status = Unix.waitpid [] pid in
      { status; stdout = read_file "stdout"; stderr = read_file "stderr" })

let assert_exit expected result =
  if result.status <> Unix.WEXITED expected then
    let actual =
      match result.status with
      | Unix.WEXITED code -> Printf.sprintf "exit %d" code
      | Unix.WSIGNALED signal -> Printf.sprintf "signal %d" signal
      | Unix.WSTOPPED signal -> Printf.sprintf "stopped by signal %d" signal
    in
    failwith
      (Printf.sprintf "Expected exit %d, got %s\nstdout: %s\nstderr: %s"
         expected actual result.stdout result.stderr)

let assert_contains text fragment =
  let rec contains_from index =
    index + String.length fragment <= String.length text
    && (String.sub text index (String.length fragment) = fragment
       || contains_from (index + 1))
  in
  if not (contains_from 0) then
    failwith (Printf.sprintf "Expected %S in %S" fragment text)

let assert_error arguments message =
  let result = run arguments in
  assert_exit 2 result;
  assert_contains result.stderr message

let test_help () =
  List.iter
    (fun option ->
      with_fixture (fun () ->
          let result = run [ option ] in
          assert_exit 0 result;
          assert (result.stderr = "");
          List.iter
            (assert_contains result.stdout)
            [
              "Usage:";
              "--learning-rate";
              "--epochs";
              "--data";
              "--split";
              "--predict";
              "0.01";
              "100";
            ]))
    [ "--help"; "-help" ]

let test_invalid_learning_rates () =
  List.iter
    (fun rate ->
      with_fixture (fun () ->
          assert_error
            [ "--learning-rate"; rate ]
            "learning rate must be positive and finite"))
    [ "0"; "-0.1"; "nan"; "inf"; "-inf" ]

let test_invalid_epochs () =
  List.iter
    (fun epochs ->
      with_fixture (fun () ->
          assert_error [ "--epochs"; epochs ] "epochs must be positive"))
    [ "0"; "-1" ]

let test_invalid_arguments () =
  List.iter
    (fun (arguments, message) ->
      with_fixture (fun () -> assert_error arguments message))
    [
      ([ "--learning-rate"; "abc" ], "expects a float");
      ([ "--epochs"; "1.5" ], "expects an integer");
      ([ "--learning-rate" ], "needs an argument");
      ([ "--epochs" ], "needs an argument");
      ([ "--unknown" ], "unknown option");
      ([ "unexpected.csv" ], "Unexpected argument: unexpected.csv");
    ]

let test_missing_csv () =
  with_fixture (fun () -> assert_error [ "--epochs"; "1" ] "data/sample.csv")

let test_bad_csv () =
  List.iter
    (fun (csv, message) ->
      with_fixture ~csv (fun () -> assert_error [ "--epochs"; "1" ] message))
    [
      ( "1,2,3,4,5,6,7,8,9,10,label\n",
        "row 1, column 11: expected a finite number" );
      ("1,2,3\n", "expected 11 columns, got 3");
      ("", "contains no data rows");
      ("\n\n", "contains no data rows");
      ("1,2,3,4,5,6,7,8,9,10,nan\n", "expected a finite number");
      ("1,2,3,4,5,6,7,8,9,10,inf\n", "expected a finite number");
      ("1,2,3,4,5,6,7,8,9,10,\n", "expected a finite number");
      ("\"unterminated", "Malformed CSV");
    ]

let csv_rows count =
  String.concat ""
    (List.init count (fun _ ->
         "0.1,-0.2,0.3,-0.4,0.5,-0.6,0.7,-0.8,0.9,-1,0.25\n"))

let test_insufficient_rows () =
  List.iter
    (fun count ->
      with_fixture ~csv:(csv_rows count) (fun () ->
          assert_error [ "--epochs"; "1" ] "at least 3 rows"))
    [ 1; 2 ]

let assert_report result =
  assert_exit 0 result;
  assert (result.stderr = "");
  List.iter
    (assert_contains result.stdout)
    [
      "Training for 1 epochs with learning rate 0.005";
      "Final epoch (1)";
      "Training MSE:";
      "Validation MSE:";
      "Test MSE:";
    ];
  String.split_on_char '\n' result.stdout
  |> List.iter (fun line ->
      match String.split_on_char ':' line with
      | [ label; value ]
        when List.mem label [ "Training MSE"; "Validation MSE"; "Test MSE" ] ->
          let value = float_of_string (String.trim value) in
          assert (Float.is_finite value && value >= 0.)
      | _ -> ())

let training_args = [ "--epochs"; "1"; "--learning-rate"; "0.005" ]

let test_training () =
  with_fixture ~csv:(csv_rows 10) (fun () ->
      let result = run training_args in
      assert_report result;
      assert_contains result.stdout
        "Split: 8 training, 1 validation, 1 test rows")

let test_splits () =
  with_fixture ~csv:(csv_rows 10) (fun () ->
      let result = run (training_args @ [ "--split"; "6,2,2" ]) in
      assert_report result;
      assert_contains result.stdout
        "Split: 6 training, 2 validation, 2 test rows";
      List.iter
        (fun text -> assert_error [ "--split"; text ] "Split")
        [
          "0,5,5";
          "-1,5,6";
          "1,2";
          "a,b,c";
          "1,1,1";
          Printf.sprintf "%d,1,1" max_int;
        ];
      let result = run ~input:"\n5,3,2\n\n" training_args in
      assert_report result;
      assert_contains result.stdout
        "Split: 5 training, 3 validation, 2 test rows";
      let result = run ~input:"\nbad\n6,2,2\n\n" training_args in
      assert_exit 0 result;
      assert_contains result.stderr "Split must have the form";
      assert_contains result.stdout
        "Split: 6 training, 2 validation, 2 test rows")

let test_prediction () =
  with_fixture ~csv:(csv_rows 10) (fun () ->
      write_file "features.csv" "0.1,-0.2,0.3,-0.4,0.5,-0.6,0.7,-0.8,0.9,-1\n";
      write_file "labelled.csv" (csv_rows 2);
      let result =
        run
          (training_args
          @ [
              "--data";
              "data/sample.csv";
              "--split";
              "6,2,2";
              "--predict";
              "features.csv";
              "--predict";
              "labelled.csv";
            ])
      in
      assert_report result;
      List.iter
        (assert_contains result.stdout)
        [
          "Predictions for features.csv";
          "Predictions for labelled.csv";
          "row,prediction\n1,";
          "\n2,";
          "Prediction MSE:";
        ];
      let predictions =
        String.split_on_char '\n' result.stdout
        |> List.filter_map (fun line ->
            match String.split_on_char ',' line with
            | [ ("1" | "2"); value ] -> Some (float_of_string value)
            | _ -> None)
      in
      (match predictions with
      | [ first; second; third ] ->
          assert (Float.is_finite first);
          assert (first = second && second = third);
          let expected_mse = (first -. 0.25) ** 2. in
          let actual_mse =
            String.split_on_char '\n' result.stdout
            |> List.find_map (fun line ->
                match String.split_on_char ':' line with
                | [ "Prediction MSE"; value ] -> Some (float_of_string value)
                | _ -> None)
            |> Option.get
          in
          assert (abs_float (actual_mse -. expected_mse) < 1e-6)
      | _ -> failwith "Expected one unlabelled and two labelled predictions");
      let result =
        run ~input:"features.csv\nlabelled.csv\n\n"
          (training_args @ [ "--data"; "data/sample.csv"; "--split"; "6,2,2" ])
      in
      assert_report result;
      assert_contains result.stdout "Predictions for labelled.csv";
      let result =
        run ~input:"missing.csv\nfeatures.csv\n\n"
          (training_args @ [ "--data"; "data/sample.csv"; "--split"; "6,2,2" ])
      in
      assert_exit 0 result;
      assert_contains result.stderr "Cannot read CSV";
      assert_contains result.stdout "Predictions for features.csv")

let test_prediction_errors () =
  with_fixture ~csv:(csv_rows 3) (fun () ->
      List.iter
        (fun (contents, message) ->
          write_file "bad.csv" contents;
          assert_error
            (training_args
            @ [
                "--data";
                "data/sample.csv";
                "--split";
                "1,1,1";
                "--predict";
                "bad.csv";
              ])
            message)
        [
          ("1,2\n", "expected 10 feature columns or 11 columns");
          (csv_rows 1 ^ "1,2\n", "expected 11 columns, got 2");
          ("", "contains no data rows");
        ])

let test_custom_training_path () =
  with_fixture (fun () ->
      write_file "custom.csv" (csv_rows 3);
      let result = run ~input:"custom.csv\n1,1,1\n\n" training_args in
      assert_report result;
      assert_contains result.stdout
        "Split: 1 training, 1 validation, 1 test rows";
      assert_report
        (run (training_args @ [ "--data"; "custom.csv"; "--split"; "1,1,1" ])))

let () =
  List.iter
    (fun (name, test) ->
      try test ()
      with exn ->
        failwith (Printf.sprintf "%s: %s" name (Printexc.to_string exn)))
    [
      ("help without a dataset", test_help);
      ("invalid learning rates", test_invalid_learning_rates);
      ("invalid epochs", test_invalid_epochs);
      ("invalid arguments", test_invalid_arguments);
      ("missing CSV", test_missing_csv);
      ("invalid CSV", test_bad_csv);
      ("insufficient rows", test_insufficient_rows);
      ("training and reporting", test_training);
      ("custom splits", test_splits);
      ("prediction", test_prediction);
      ("prediction errors", test_prediction_errors);
      ("custom training path", test_custom_training_path);
    ];
  print_endline "Main executable tests passed"
