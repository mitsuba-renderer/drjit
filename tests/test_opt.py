import drjit as dr
from drjit.opt import Adam, SGD, RMSProp, AdamW, GradScaler, Muon
import pytest


@pytest.test_arrays("is_diff,float,shape=(*)")
def test01_basic(t):
    opt = Adam(1e-3)
    assert opt.learning_rate() == 1e-3
    opt.set_learning_rate(1e-4)
    assert opt.learning_rate() == 1e-4

    with pytest.raises(KeyError, match="nonexistent"):
        opt["nonexistent"]

    with pytest.raises(TypeError, match='cannot register parameter "x" of type "int"'):
        opt["x"] = 1  # type: ignore

    with pytest.raises(RuntimeError, match='parameter "x" is empty'):
        opt["x"] = t()

    # Ensure that the optimizer makes a copy
    x = t(1)
    opt["x"] = x
    x += 1
    assert (x == 2) and (opt["x"] == 1)
    assert dr.grad_enabled(opt["x"])

    opt.set_learning_rate(x=1e-5)
    assert opt.learning_rate() == 1e-4
    assert opt.learning_rate("x") == 1e-5

    opt.update(x=t(4))
    opt.update({"y": t(5)})
    assert opt["x"] == 4 and opt["y"] == 5
    assert len(opt) == 2
    assert list(opt.keys()) == ["x", "y"]
    assert list(opt.values()) == [t(4), t(5)]
    assert list(opt.items()) == [("x", t(4)), ("y", t(5))]
    assert "x" in opt and "z" not in opt
    del opt["x"]
    assert "x" not in opt and len(opt) == 1

    assert (
        str(opt) == "Adam[\n"
        "  parameters = ['y'],\n"
        "  total_count = 1,\n"
        "  lr = {'default': 0.0001},\n"
        "  beta = (0.9, 0.999),\n"
        "  epsilon = 1e-08\n"
        "]"
    )


@pytest.test_arrays("is_diff,float,shape=(*),float32")
def test02_sgd(t):
    # Spot-check a run of the SGD optimizer against PyTorch
    #
    # Reference:
    #
    # import torch
    #
    # x = torch.Tensor([1.0])
    # x.requires_grad_()
    # opt = torch.optim.SGD(lr = .1, params=(x,))
    #
    # for _ in range(10):
    #     opt.zero_grad()
    #     loss = (x - 2)**2
    #     loss.backward()
    #     opt.step()
    #     print(f'{x[0].item()}, ', end='')

    x = t(1)
    opt = SGD(lr=0.1, params={"x": x})

    xv = []
    for _ in range(10):
        dr.backward((opt["x"] - 2) ** 2)
        opt.step()
        xv.append(opt["x"][0])

    ref = [
        1.2000000476837158,
        1.3600000143051147,
        1.4880000352859497,
        1.590399980545044,
        1.672320008277893,
        1.7378560304641724,
        1.7902848720550537,
        1.8322279453277588,
        1.865782380104065,
        1.8926259279251099,
    ]
    assert dr.allclose(xv, ref)


@pytest.test_arrays("is_diff,float,shape=(*),float32")
def test03_sgd_momentum(t):
    # Spot-check a run of the SGD optimizer with momentum against PyTorch
    #
    # Reference:
    #
    # import torch
    #
    # x = torch.Tensor([1.0])
    # x.requires_grad_()
    # opt = torch.optim.SGD(lr = .1, momentum=.9, params=(x,))
    #
    # for _ in range(10):
    #     opt.zero_grad()
    #     loss = (x - 2)**2
    #     loss.backward()
    #     opt.step()
    #     print(f'{x[0].item()}, ', end='')
    x = t(1)
    opt = SGD(lr=0.1, momentum=0.9, params={"x": x})

    xv = []
    for _ in range(10):
        dr.backward((opt["x"] - 2) ** 2)
        opt.step()
        xv.append(opt["x"][0])

    ref = [
        1.2000000476837158,
        1.540000081062317,
        1.9380000829696655,
        2.3085999488830566,
        2.5804200172424316,
        2.7089738845825195,
        2.682877540588379,
        2.522815465927124,
        2.2741963863372803,
        1.9955999851226807,
    ]
    assert dr.allclose(xv, ref)


@pytest.test_arrays("is_diff,float,shape=(*),float32")
def test04_sgd_momentum_nesterov(t):
    # Spot-check a run of the SGD optimizer with momentum
    # and Nesterov-style update against PyTorch
    #
    # Reference:
    #
    # import torch
    #
    # x = torch.Tensor([1.0])
    # x.requires_grad_()
    # opt = torch.optim.SGD(lr = .1, momentum=.9, nesterov=True, params=(x,))
    #
    # for _ in range(10):
    #     opt.zero_grad()
    #     loss = (x - 2)**2
    #     loss.backward()
    #     opt.step()
    #     print(f'{x[0].item()}, ', end='')

    x = t(1)
    opt = SGD(lr=0.1, momentum=0.9, nesterov=True, params={"x": x})

    xv = []
    for _ in range(10):
        dr.backward((opt["x"] - 2) ** 2)
        opt.step()
        xv.append(opt["x"][0])

    ref = [
        1.3799999952316284,
        1.7775999307632446,
        2.108351945877075,
        2.3248229026794434,
        2.415717363357544,
        2.3980178833007812,
        2.305670738220215,
        2.178046703338623,
        2.0505480766296387,
        1.9486393928527832,
    ]

    print(f"{ref=}")
    print(f"{xv=}")

    assert dr.allclose(xv, ref)


@pytest.test_arrays("is_diff,float,shape=(*),float32")
def test05_rmsprop(t):
    # Spot-check a run of the RMSProp optimizer against PyTorch
    #
    # Reference:
    #
    # import torch
    #
    # x = torch.Tensor([1.0])
    # x.requires_grad_()
    # opt = torch.optim.RMSprop(lr = .02, params=(x,))
    #
    # for i in range(10):
    #     opt.zero_grad()
    #     loss = (x - 2)**2
    #     loss.backward()
    #     opt.step()
    #     print(f'{x[0].item()}, ', end='')

    x = t(1)
    opt = RMSProp(lr=0.02, params={"x": x})

    xv = []
    for _ in range(10):
        dr.backward((opt["x"] - 2) ** 2)
        opt.step()
        xv.append(opt["x"][0])

    ref = [
        1.1999999284744263,
        1.3253216743469238,
        1.4191335439682007,
        1.4943490028381348,
        1.5568580627441406,
        1.609941005706787,
        1.655657410621643,
        1.6954096555709839,
        1.730210781097412,
        1.7608258724212646,
    ]
    assert dr.allclose(xv, ref)


@pytest.test_arrays("is_diff,float,shape=(*),float32")
def test05b_rmsprop_small_grad(t):
    # Spot-check RMSProp against PyTorch with small gradients (comparable to default eps=1e-8)
    #
    # Reference:
    #
    # import torch
    #
    # x = torch.Tensor([1.0])
    # x.requires_grad_()
    # opt = torch.optim.RMSprop(lr=0.02, params=(x,))
    #
    # for _ in range(10):
    #     opt.zero_grad()
    #     loss = 1e-7 * (x - 2)**2
    #     loss.backward()
    #     opt.step()
    #     print(f'{x[0].item()}, ', end='')

    x = t(1)
    opt = RMSProp(lr=0.02, params={"x": x})

    xv = []
    for _ in range(10):
        dr.backward(1e-7 * (opt["x"] - 2) ** 2)
        opt.step()
        xv.append(opt["x"][0])

    ref = [
        1.1333333253860474,
        1.2285969257354736,
        1.3048696517944336,
        1.3690266609191895,
        1.4245071411132812,
        1.4733377695083618,
        1.516838788986206,
        1.5559316873550415,
        1.5912929773330688,
        1.6234389543533325,
    ]
    assert dr.allclose(xv, ref)


@pytest.test_arrays("is_diff,float,shape=(*),float32")
def test06_adam(t):
    # Spot-check a run of the Adam optimizer against PyTorch
    #
    # Reference:
    #
    # import torch
    #
    # x = torch.Tensor([1.0])
    # x.requires_grad_()
    # opt = torch.optim.Adam(lr = .5, params=(x,))
    #
    # for _ in range(10):
    #     opt.zero_grad()
    #     loss = (x - 2)**2
    #     loss.backward()
    #     opt.step()
    #     print(f'{x[0].item()}, ', end='')

    x = t(1)
    opt = Adam(lr=0.5, params={"x": x})

    xv = []
    for _ in range(10):
        dr.backward((opt["x"] - 2) ** 2)
        opt.step()
        xv.append(opt["x"][0])

    ref = [
        1.5,
        1.9660897254943848,
        2.335904598236084,
        2.542322874069214,
        2.585475206375122,
        2.5110909938812256,
        2.36381196975708,
        2.179222583770752,
        1.9882574081420898,
        1.8196619749069214,
    ]
    assert dr.allclose(xv, ref)


@pytest.test_arrays("is_diff,float,shape=(*),float32")
def test06b_adam_amsgrad(t):
    # Spot-check a run of the Adam optimizer with AMSGrad against PyTorch
    #
    # Reference:
    #
    # import torch
    #
    # x = torch.Tensor([1.0])
    # x.requires_grad_()
    # opt = torch.optim.Adam(lr=0.5, amsgrad=True, params=(x,))
    #
    # for _ in range(10):
    #     opt.zero_grad()
    #     loss = (x - 2)**2
    #     loss.backward()
    #     opt.step()
    #     print(f'{x[0].item()}, ', end='')

    x = t(1)
    opt = Adam(lr=0.5, amsgrad=True, params={"x": x})

    xv = []
    for _ in range(10):
        dr.backward((opt["x"] - 2) ** 2)
        opt.step()
        xv.append(opt["x"][0])

    ref = [
        1.5,
        1.9660897254943848,
        2.3358898162841797,
        2.5423123836517334,
        2.585469961166382,
        2.511090040206909,
        2.363814353942871,
        2.179227113723755,
        1.9882631301879883,
        1.8197473287582397
    ]
    assert dr.allclose(xv, ref)


@pytest.test_arrays("is_diff,float,shape=(*),float32")
def test06c_adam_small_grad(t):
    # Spot-check Adam against PyTorch with small gradients (comparable to default eps=1e-8)
    #
    # Reference:
    #
    # import torch
    #
    # x = torch.Tensor([1.0])
    # x.requires_grad_()
    # opt = torch.optim.Adam(lr=0.5, params=(x,))
    #
    # for _ in range(10):
    #     opt.zero_grad()
    #     loss = 1e-8 * (x - 2)**2
    #     loss.backward()
    #     opt.step()
    #     print(f'{x[0].item()}, ', end='')

    x = t(1)
    opt = Adam(lr=0.5, params={"x": x})

    xv = []
    for _ in range(10):
        dr.backward(1e-8 * (opt["x"] - 2) ** 2)
        opt.step()
        xv.append(opt["x"][0])

    ref = [
        1.3333332538604736,
        1.6387817859649658,
        1.9056930541992188,
        2.123138427734375,
        2.283219814300537,
        2.3842251300811768,
        2.430891990661621,
        2.4319348335266113,
        2.397340774536133,
        2.336829662322998,
    ]
    assert dr.allclose(xv, ref)


@pytest.test_arrays("is_diff,float,shape=(*),float32")
def test07_adam_incompat_shape(t):
    opt = Adam(lr=1)
    opt["x"] = t(1, 2, 3)
    opt["x"].grad = t(-1, -1, -1)
    opt.step()
    assert dr.allclose(opt.state['x'][-1][1], -1e-1)
    assert dr.allclose(opt.state['x'][-1][2], 1e-3)
    opt["x"] = t(1, 2, 3)
    assert dr.allclose(opt.state['x'][-1][1], -1e-1)
    assert dr.allclose(opt.state['x'][-1][2], 1e-3)
    opt["x"] = t(1, 2, 3, 4)
    assert dr.allclose(opt.state['x'][-1][1], 0)
    assert dr.allclose(opt.state['x'][-1][2], 0)


@pytest.test_arrays("is_diff,float,shape=(),is_tensor,float32")
def test08_amp(t):
    t16 = dr.float16_array_t(t)
    opt = Adam(lr=1, params={'x': dr.full(t, 1, (2,2))})
    scaler = GradScaler(debug=True)

    for it in range(20):
        loss = t((t16(opt["x"]) - 2) ** 2)
        scaled_loss = scaler.scale(loss)
        dr.backward_from(scaled_loss)
        scaler.step(opt)
    assert dr.shape(opt["x"] == (2, 2))
    assert dr.allclose(opt["x"], 2.00245)

@pytest.test_arrays("is_diff,float,shape=(3, *),float32")
def test09_optimize_nested(t):
    # Test that nested arrays are correctly handled
    opt = Adam(lr=1)
    opt["x"] = t(1, 2, 3)
    opt["x"].grad = t(-1, -1, -1)
    opt.step()
    opt["x"].grad = t(-1, -1, -1)
    opt.step()
    assert dr.width(opt["x"]) == 1


@pytest.test_arrays("is_diff,float,shape=(*),float32")
def test11_adamw(t):
    # Spot-check a run of the AdamW optimizer against PyTorch
    #
    # Reference:
    #
    # import torch
    #
    # x = torch.Tensor([1.0])
    # x.requires_grad_()
    # opt = torch.optim.AdamW(lr = .5, weight_decay=0.01, params=(x,))
    #
    # for _ in range(10):
    #     opt.zero_grad()
    #     loss = (x - 2)**2
    #     loss.backward()
    #     opt.step()
    #     print(f'{x[0].item()}, ', end='')

    x = t(1)
    opt = AdamW(lr=0.5, weight_decay=0.01, params={"x": x})

    xv = []
    for _ in range(10):
        dr.backward((opt["x"] - 2) ** 2)
        opt.step()
        xv.append(opt["x"][0])

    ref = [
        1.494999885559082,
        1.954341173171997,
        2.318138837814331,
        2.5214834213256836,
        2.5630908012390137,
        2.4874978065490723,
        2.339653491973877,
        2.1559929847717285,
        1.9682894945144653,
        1.8056352138519287
    ]
    assert dr.allclose(xv, ref)


@pytest.test_arrays("is_diff,float32,is_tensor,is_jit")
def test11b_muon(t):
    # Regression test for the Muon optimizer on a 2x2 tensor. The
    # reference values below were observed from this implementation and
    # exist solely to detect unintended changes in future revisions.
    Array = dr.array_t(t)
    x = t(Array(1.0, 2.0, 3.0, 4.0), shape=(2, 2))
    target = t(Array(0.5, 1.0, 1.5, 2.0), shape=(2, 2))
    opt = Muon(lr=0.1, params={"x": x})

    xv = []
    for _ in range(5):
        diff = (opt["x"] - target).array
        dr.backward(dr.sum(diff * diff))
        opt.step()
        xv.append(list(opt["x"].array))

    ref = [
        [1.068066120147705, 1.9174460172653198, 2.925870418548584, 3.9740560054779053],
        [1.1246968507766724, 1.843029260635376,  2.8568994998931885, 3.9446542263031006],
        [1.168973445892334,  1.7773514986038208, 2.7934353351593018, 3.9114456176757812],
        [1.082324504852295,  1.803946614265442,  2.787897825241089,  3.8374311923980713],
        [1.1550300121307373, 1.7182414531707764, 2.7118663787841797, 3.8130948543548584],
    ]
    assert dr.allclose(xv, ref, atol=1e-4)


@pytest.mark.parametrize("optimizer_class", [SGD, RMSProp, Adam])
@pytest.mark.parametrize("promote_fp16", [False, True])
@pytest.test_arrays("is_diff,float,shape=(*),float32")
def test12_promote_fp16(optimizer_class, promote_fp16, t):
    """Demonstrate that without FP16->FP32 promotion, rounding error can break optimizations"""
    t16 = dr.float16_array_t(t)


    # Starting point and target
    x = t16(100)
    target = 101

    opt = optimizer_class(lr=1e-2, promote_fp16=promote_fp16)
    opt["x"] = x
    n_steps = 200

    for _ in range(n_steps):
        loss = (opt["x"] - target) ** 2 # Simple quadratic loss
        dr.backward(loss)
        opt.step()

    # Check internal representation
    assert dr.type_v(opt.state["x"][0]) == (dr.VarType.Float32 if promote_fp16 else dr.VarType.Float16)

    # Check returned result
    final_value = opt["x"]
    assert dr.type_v(final_value) == dr.VarType.Float16

    success = (abs(final_value[0]-target) < 0.1) == promote_fp16
    if not success:
        print(f"  Target: {target}, Final: {final_value[0]:.8f}")
    assert success


@pytest.test_arrays("is_diff,float32,shape=(*)")
def test13_array_valued_lr(t):
    # An array-valued learning rate is stored by reference. Ensure that the
    # optimizer does not scale it in place while assembling the step size.
    lr = dr.opaque(t, 1e-2)
    opt = Adam(lr=lr, params={"x": t(1)})

    prev = t(1)
    for _ in range(4):
        dr.backward(dr.sum(dr.square(opt["x"])))
        opt.step()
        assert dr.allclose(lr, 1e-2)
        assert dr.all(opt["x"] < prev)
        prev = dr.detach(opt["x"])
