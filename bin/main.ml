open CS3110NNProject
module T = Tensor
module M = Mlp
module Tr = Training

exception Input_error of string

let input_error format =
  Printf.ksprintf (fun message -> raise (Input_error message)) format

(** CSVs have no header; training rows contain ten features and a final label.
    Prediction rows may omit the label. Blank lines are ignored. *)
let data_of_csv path =
  let rows =
    try Csv.load path with
    | Sys_error message -> input_error "Cannot read CSV %S: %s" path message
    | Csv.Failure _ -> input_error "Malformed CSV in %S" path
  in
  let rows =
    rows
    |> List.mapi (fun i row -> (i + 1, row))
    |> List.filter (fun (_, row) ->
        match row with
        | [] -> false
        | [ cell ] -> String.trim cell <> ""
        | _ -> true)
    |> List.map (fun (line, row) ->
        List.mapi
          (fun column cell ->
            match float_of_string_opt (String.trim cell) with
            | Some value when Float.is_finite value -> value
            | _ ->
                input_error
                  "CSV %S, row %d, column %d: expected a finite number, got %S"
                  path line (column + 1) cell)
          row)
  in
  if rows = [] then input_error "CSV %S contains no data rows" path;
  rows

let check_columns path expected rows =
  List.iteri
    (fun i row ->
      if List.length row <> expected then
        input_error "CSV %S, data row %d: expected %d columns, got %d" path
          (i + 1) expected (List.length row))
    rows

let split rows count =
  let rec loop acc remaining count =
    if count = 0 then (List.rev acc, remaining)
    else
      match remaining with
      | head :: tail -> loop (head :: acc) tail (count - 1)
      | [] -> input_error "Split sizes exceed the number of data rows"
  in
  loop [] rows count

let tensors rows =
  let features, labels = List.split (List.map (fun row -> split row 10) rows) in
  (T.tensor_of_2d_list features, T.tensor_of_2d_list labels)

(** EOF accepts defaults and ends inference, allowing noninteractive runs. *)
let prompt message =
  Printf.printf "%s%!" message;
  try String.trim (read_line ()) with End_of_file -> ""

let parse_split text =
  match String.split_on_char ',' text |> List.map String.trim with
  | [ train; validation; test ] -> (
      match
        ( int_of_string_opt train,
          int_of_string_opt validation,
          int_of_string_opt test )
      with
      | Some train, Some validation, Some test
        when train > 0 && validation > 0 && test > 0 -> (train, validation, test)
      | _ -> input_error "Split sizes must be three positive integer row counts"
      )
  | _ -> input_error "Split must have the form TRAIN,VAL,TEST (row counts)"

let check_split total (train, validation, test) =
  (* Subtraction avoids overflowing a sum supplied on the command line. *)
  if
    train > total
    || validation > total - train
    || test <> total - train - validation
  then input_error "Split sizes must sum to the dataset's %d rows" total

let choose_split total supplied =
  if total < 3 then
    input_error "Training CSV needs at least 3 rows for train/validation/test";
  match supplied with
  | Some sizes ->
      check_split total sizes;
      sizes
  | None ->
      let train =
        min (total - 2) (max 1 ((total / 10 * 8) + (total mod 10 * 8 / 10)))
      in
      let validation = max 1 (total / 10) in
      let defaults = (train, validation, total - train - validation) in
      let rec ask () =
        let answer =
          prompt
            (Printf.sprintf "Train,validation,test row counts [%d,%d,%d]: "
               train validation
               (total - train - validation))
        in
        if answer = "" then defaults
        else
          try
            let sizes = parse_split answer in
            check_split total sizes;
            sizes
          with Input_error message ->
            Printf.eprintf "Error: %s\n%!" message;
            ask ()
      in
      ask ()

let run () =
  let learning_rate = ref 0.01 in
  let epochs = ref 100 in
  let data = ref None in
  let sizes = ref None in
  let prediction_paths = ref [] in
  Arg.parse
    [
      ( "--learning-rate",
        Arg.Float
          (fun rate ->
            if rate <= 0. || not (Float.is_finite rate) then
              raise (Arg.Bad "learning rate must be positive and finite");
            learning_rate := rate),
        "RATE Learning rate (default 0.01)" );
      ( "--epochs",
        Arg.Int
          (fun count ->
            if count <= 0 then raise (Arg.Bad "epochs must be positive");
            epochs := count),
        "COUNT Number of epochs (default 100)" );
      ( "--data",
        Arg.String (fun path -> data := Some path),
        "CSV Training CSV: ten features then a label, no header (default \
         data/sample.csv)" );
      ( "--split",
        Arg.String
          (fun text ->
            try sizes := Some (parse_split text)
            with Input_error message -> raise (Arg.Bad message)),
        "TRAIN,VAL,TEST Positive row counts using every row (default roughly \
         80/10/10 percent)" );
      ( "--predict",
        Arg.String (fun path -> prediction_paths := path :: !prediction_paths),
        "CSV Prediction CSV: ten features, optionally a label; may be repeated"
      );
    ]
    (fun argument -> raise (Arg.Bad ("Unexpected argument: " ^ argument)))
    "Usage: CS3110NNProject [--data CSV] [--split TRAIN,VAL,TEST]\n\
    \       [--learning-rate RATE] [--epochs COUNT] [--predict CSV]";
  let path =
    match !data with
    | Some path -> path
    | None ->
        let answer = prompt "Training CSV [data/sample.csv]: " in
        if answer = "" then "data/sample.csv" else answer
  in
  let rows = data_of_csv path in
  check_columns path 11 rows;
  let train_count, validation_count, test_count =
    choose_split (List.length rows) !sizes
  in
  let train, remaining = split rows train_count in
  let validation, test = split remaining validation_count in
  let x_train, y_train = tensors train in
  let x_val, y_val = tensors validation in
  let x_test, y_test = tensors test in
  let net =
    M.create ~input_dim:10
      [
        { M.units = 256; M.activation = Relu };
        { M.units = 1; M.activation = Identity };
      ]
  in
  let forward = M.forward net in
  let loss_fn = Autograd.mse_loss in
  Printf.printf "Split: %d training, %d validation, %d test rows\n" train_count
    validation_count test_count;
  Printf.printf "Training for %d epochs with learning rate %g\n%!" !epochs
    !learning_rate;
  let parameters, history =
    Tr.train ~validation:(x_val, y_val) ~learning_rate:!learning_rate
      ~epochs:!epochs ~forward ~loss_fn
      ~parameters:(M.init_parameters ~seed:42 net)
      ~inputs:x_train ~targets:y_train ()
  in
  Printf.printf "\nFinal epoch (%d)\nTraining MSE: %.6f\n" !epochs
    (List.hd (List.rev history.train_losses));
  Option.iter
    (fun losses ->
      Printf.printf "Validation MSE: %.6f\n" (List.hd (List.rev losses)))
    history.validation_losses;
  Printf.printf "Test MSE: %.6f\n%!"
    (Tr.evaluate ~forward ~loss_fn ~parameters ~inputs:x_test ~targets:y_test);
  let predict path =
    let rows = data_of_csv path in
    let columns = List.length (List.hd rows) in
    if columns <> 10 && columns <> 11 then
      input_error
        "Prediction CSV %S: expected 10 feature columns or 11 columns \
         including a label"
        path;
    check_columns path columns rows;
    let inputs, targets =
      if columns = 11 then
        let inputs, targets = tensors rows in
        (inputs, Some targets)
      else (T.tensor_of_2d_list rows, None)
    in
    let predictions = Tr.predict ~forward ~parameters ~inputs in
    Printf.printf "\nPredictions for %s\nrow,prediction\n" path;
    List.iteri
      (fun i _ ->
        Printf.printf "%d,%.10g\n" (i + 1) (T.lookup predictions [ i; 0 ]))
      rows;
    Option.iter
      (fun targets ->
        Printf.printf "Prediction MSE: %.6f\n"
          (Tr.evaluate ~forward ~loss_fn ~parameters ~inputs ~targets))
      targets
  in
  List.iter predict (List.rev !prediction_paths);
  let rec inference () =
    let path = prompt "Prediction CSV (blank to finish): " in
    if path <> "" then begin
      (try predict path
       with Input_error message -> Printf.eprintf "Error: %s\n%!" message);
      inference ()
    end
  in
  inference ()

let () =
  try run ()
  with Input_error message ->
    Printf.eprintf "Error: %s\n%!" message;
    exit 2
