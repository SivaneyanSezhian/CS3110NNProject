open CS3110NNProject
module A = Autograd
module M = Mlp
module T = Tensor

let matrix = T.tensor_of_2d_list

let assert_invalid f =
  let raised =
    try
      ignore (f ());
      false
    with Invalid_argument _ -> true
  in
  assert raised

let net =
  M.create ~input_dim:2
    [
      { M.units = 3; activation = M.Relu };
      { M.units = 1; activation = M.Identity };
    ]

let test_create () =
  assert (M.input_dim net = 2);
  assert (M.output_dim net = 1);
  (* 2 * 3 + 3 in the first layer and 3 * 1 + 1 in the second. *)
  assert (M.num_parameters net = 13)

let test_invalid_create () =
  let relu = { M.units = 1; activation = M.Relu } in
  assert_invalid (fun () -> M.create ~input_dim:0 [ relu ]);
  assert_invalid (fun () -> M.create ~input_dim:2 []);
  assert_invalid (fun () ->
      M.create ~input_dim:2 [ { M.units = 0; activation = M.Relu } ])

let test_init_parameters () =
  let params = M.init_parameters ~seed:0 net in
  assert (
    List.map T.get_dims params = [ [ 2; 3 ]; [ 1; 3 ]; [ 3; 1 ]; [ 1; 1 ] ]);
  assert (List.nth params 1 = T.zeroes [ 1; 3 ]);
  assert (List.nth params 3 = T.zeroes [ 1; 1 ]);
  assert (M.init_parameters ~seed:0 net = params)

let test_forward () =
  let small =
    M.create ~input_dim:2
      [
        { M.units = 2; activation = M.Relu };
        { M.units = 1; activation = M.Identity };
      ]
  in
  let params =
    [
      matrix [ [ 1.; -1. ]; [ 2.; 1. ] ];
      matrix [ [ 0.5; -0.5 ] ];
      matrix [ [ 1. ]; [ 2. ] ];
      matrix [ [ -1. ] ];
    ]
  in
  let inputs = matrix [ [ 1.; 2. ]; [ 3.; -1. ] ] in
  let output = M.forward small (List.map A.make params) inputs in
  (* The hidden rows are [5.5; 0.5] and [1.5; -4.5] before ReLU, so the second
     row loses its negative unit. *)
  assert (A.value output = matrix [ [ 5.5 ]; [ 0.5 ] ])

let test_activations () =
  let run activation =
    let single = M.create ~input_dim:1 [ { M.units = 1; activation } ] in
    let params = [ A.make (matrix [ [ 1. ] ]); A.make (matrix [ [ 0. ] ]) ] in
    T.lookup (A.value (M.forward single params (matrix [ [ -2. ] ]))) [ 0; 0 ]
  in
  assert (run M.Identity = -2.);
  assert (run M.Relu = 0.);
  assert (run M.Sigmoid = 1. /. (1. +. exp 2.));
  assert (run M.Tanh = tanh (-2.))

let test_invalid_forward () =
  let params = List.map A.make (M.init_parameters ~seed:0 net) in
  let inputs = matrix [ [ 1.; 2. ] ] in
  assert_invalid (fun () -> M.forward net params (matrix [ [ 1. ] ]));
  assert_invalid (fun () -> M.forward net (List.tl params) inputs);
  assert_invalid (fun () -> M.forward net (List.rev params) inputs)

let test_bce_gradients () =
  let classifier =
    M.create ~input_dim:1 [ { M.units = 1; activation = M.Sigmoid } ]
  in
  let params = [ A.make (matrix [ [ 0. ] ]); A.make (matrix [ [ 0. ] ]) ] in
  let inputs = matrix [ [ -2. ]; [ -1. ]; [ 1. ]; [ 2. ] ] in
  let targets = matrix [ [ 0. ]; [ 0. ]; [ 0. ]; [ 1. ] ] in
  let loss = A.bce_loss (M.forward classifier params inputs) targets in
  A.backward loss;
  (* Every prediction is 0.5, so row i contributes (0.5 - target_i) / 4.
     Unbalanced targets keep the bias gradient nonzero. *)
  assert (T.lookup (A.value loss) [] = -.log 0.5);
  assert (A.grad (List.nth params 0) = matrix [ [ -0.5 ] ]);
  assert (A.grad (List.nth params 1) = matrix [ [ 0.25 ] ])

(** [loss_of net inputs targets params] is the MSE of [net] with [params]. *)
let loss_of net inputs targets params =
  T.lookup
    (A.value
       (A.mse_loss (M.forward net (List.map A.make params) inputs) targets))
    []

(** [nudge params k index delta] adds [delta] to one entry of parameter [k]. *)
let nudge params k index delta =
  List.mapi
    (fun i p ->
      if i <> k then p
      else
        T.make_tensor (T.get_dims p) (fun ix ->
            T.lookup p ix +. if ix = index then delta else 0.))
    params

let test_multilayer_gradients () =
  let deep =
    M.create ~input_dim:3
      [
        { M.units = 4; activation = M.Tanh };
        { M.units = 3; activation = M.Sigmoid };
        { M.units = 2; activation = M.Identity };
      ]
  in
  let params = M.init_parameters ~seed:7 deep in
  let inputs =
    T.make_tensor [ 5; 3 ] (function
      | [ i; j ] -> sin (float_of_int ((3 * i) + j))
      | _ -> assert false)
  in
  let targets =
    T.make_tensor [ 5; 2 ] (function
      | [ i; j ] -> cos (float_of_int (i + j))
      | _ -> assert false)
  in
  let nodes = List.map A.make params in
  A.backward (A.mse_loss (M.forward deep nodes inputs) targets);
  (* Compare each gradient with the change in loss when that one entry is nudged
     up and down by [eps]. *)
  let eps = 1e-6 in
  List.iteri
    (fun k p ->
      let rows, cols =
        match T.get_dims p with
        | [ r; c ] -> (r, c)
        | _ -> assert false
      in
      let analytic = A.grad (List.nth nodes k) in
      for i = 0 to rows - 1 do
        for j = 0 to cols - 1 do
          let loss delta =
            loss_of deep inputs targets (nudge params k [ i; j ] delta)
          in
          let numeric = (loss eps -. loss (-.eps)) /. (2. *. eps) in
          assert (Float.abs (numeric -. T.lookup analytic [ i; j ]) < 1e-6)
        done
      done)
    params

let test_strings () =
  assert (M.activation_of_string " ReLU " = Some M.Relu);
  assert (M.activation_of_string "linear" = Some M.Identity);
  assert (M.activation_of_string "softmax" = None);
  assert (M.string_of_activation M.Tanh = "tanh");
  assert (
    M.to_string net
    = "input: 2\n\
       layer 1: 2 -> 3, relu\n\
       layer 2: 3 -> 1, identity\n\
       parameters: 13")

let () =
  List.iter
    (fun (name, test) ->
      try test ()
      with exn ->
        failwith (Printf.sprintf "%s: %s" name (Printexc.to_string exn)))
    [
      ("create", test_create);
      ("invalid create", test_invalid_create);
      ("init parameters", test_init_parameters);
      ("forward", test_forward);
      ("activations", test_activations);
      ("invalid forward", test_invalid_forward);
      ("bce gradients", test_bce_gradients);
      ("multilayer gradients", test_multilayer_gradients);
      ("strings", test_strings);
    ];
  print_endline "Mlp module tests passed"
