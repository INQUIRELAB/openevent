import glob, tempfile, torch, event_vision_sdk as ue, event_vision_sdk.torch as uet

torch.manual_seed(0)
with tempfile.TemporaryDirectory() as root:
    folder = ue.datasets.fetch("poker-dvs", root=root, download=True, unpack=True)["path"]
    data = uet.FileDataset(sorted(glob.glob(str(folder) + "/*/*.npy")), representation="count_image", fused=False, labels="folder", open_kwargs=ue.datasets.read_options("poker-dvs"))
    model = torch.nn.Linear(2450, 4); opt = torch.optim.SGD(model.parameters(), 0.01)
    for step, batch in enumerate(torch.utils.data.DataLoader(data, batch_size=4, shuffle=True, collate_fn=uet.collate), 1):
        loss = torch.nn.functional.cross_entropy(model(batch["data"].float().flatten(1)), batch["label"]); opt.zero_grad(); loss.backward(); opt.step()
    print(len(data), "samples", step, "batches", tuple(batch["data"].shape))
