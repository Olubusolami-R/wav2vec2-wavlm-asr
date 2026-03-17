from datetime import datetime
from pathlib import Path

import torch
from torch.nn import CTCLoss
from torch.nn.utils.rnn import pad_sequence
from torch.nn.functional import log_softmax
from torch.optim import SGD, Adam
from decoder import decode
from utils import concat_inputs

from dataloader import get_dataloader, get_dataloader_wav


def train(model, args):
    torch.manual_seed(args.seed)
    if args.use_fbank:
        train_loader = get_dataloader(args.train_json, args.batch_size, True)
        val_loader = get_dataloader(args.val_json, args.batch_size, False)
    else:
        train_loader = get_dataloader_wav(args.train_json, args.batch_size, True)
        val_loader = get_dataloader_wav(args.val_json, args.batch_size, False)

    criterion = CTCLoss(zero_infinity=True)

    def freeze_backbone(model):
        for param in model.model.parameters():
            param.requires_grad = False

    def unfreeze_backbone(model):
        for param in model.model.parameters():
            param.requires_grad = True

    # -------- SCHEDULER SETUP --------
    # total_steps = args.num_epochs * len(train_loader)
    # constant_end = total_steps // 2   # constant for first 50%, decay for last 50%
    # base_lr = args.lr

    total_steps = args.num_epochs * len(train_loader)
    warmup_end   = int(0.10 * total_steps)
    constant_end = int(0.40 * total_steps) 
    base_lr = args.lr

    optimiser = Adam(model.parameters(), lr=base_lr)

    def get_lr(step: int) -> float:
        # if step < constant_end:
        #     return base_lr
        # else:
        #     progress = (step - constant_end) / (total_steps - constant_end)
        #     return base_lr * (1.0 - progress)
        if step < warmup_end:
            return base_lr * (step + 1) / warmup_end
        elif step < constant_end:
            return base_lr
        else:
            progress = (step - constant_end) / (total_steps - constant_end)
            return base_lr * (1.0 - progress)

    global_step = 0
    def train_one_epoch(epoch):
        nonlocal global_step
        running_loss = 0.0
        last_loss = 0.0

        for idx, data in enumerate(train_loader):
            lr = get_lr(global_step)

            for param_group in optimiser.param_groups:
                param_group["lr"] = lr
            global_step += 1
            
            inputs, in_lens, trans, durations = data
            inputs = inputs.to(args.device)
            in_lens = in_lens.to(args.device)
            if args.use_fbank:
                inputs, in_lens = concat_inputs(inputs, in_lens, factor=args.concat)
            else:
                inputs = inputs.transpose(0, 1)
                in_lens = None

            # targets = [
            #     torch.tensor(
            #         list(map(lambda x: args.vocab[x], target.split())), dtype=torch.long
            #     )
            #     for target in trans
            # ]
            targets = [
                torch.tensor(
                    [args.vocab.get(x, args.vocab['<unk>']) for x in target], dtype=torch.long
                )
                for target in trans
            ]
            out_lens = torch.tensor(
                [len(target) for target in targets], dtype=torch.long
            )
            targets = pad_sequence(targets, batch_first=True)
            targets = targets.to(args.device)

            optimiser.zero_grad()
            outputs = log_softmax(model(inputs), dim=-1)
            if in_lens is None:
                in_lens = torch.tensor(
                    [
                        outputs.shape[1] * duration / max(durations)
                        for duration in durations
                    ],
                    dtype=torch.long,
                )
                outputs = outputs.transpose(0, 1)
            loss = criterion(outputs, targets, in_lens, out_lens)
            loss.backward()
            optimiser.step()

            running_loss += loss.item()
            if idx % args.report_interval + 1 == args.report_interval:
                last_loss = running_loss / args.report_interval
                print("  batch {} loss: {}".format(idx + 1, last_loss))
                tb_x = epoch * len(train_loader) + idx + 1
                running_loss = 0.0
        return last_loss

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    Path("checkpoints/{}".format(timestamp)).mkdir(parents=True, exist_ok=True)
    best_val_loss = 1e6
    for epoch in range(args.num_epochs):
        if epoch < 3:
            freeze_backbone(model)
        else:
            unfreeze_backbone(model)

        print("EPOCH {}:".format(epoch + 1))
        model.train(True)
        avg_train_loss = train_one_epoch(epoch)

        model.train(False)
        running_val_loss = 0.0
        for idx, data in enumerate(val_loader):
            inputs, in_lens, trans, durations = data
            inputs = inputs.to(args.device)
            in_lens = in_lens.to(args.device)
            if args.use_fbank:
                inputs, in_lens = concat_inputs(inputs, in_lens, factor=args.concat)
            else:
                inputs = inputs.transpose(0, 1)
                in_lens = None

            targets = [
                torch.tensor(
                    [args.vocab.get(x, args.vocab['<unk>']) for x in target], dtype=torch.long
                )
                for target in trans
            ]
            out_lens = torch.tensor(
                [len(target) for target in targets], dtype=torch.long
            )
            targets = pad_sequence(targets, batch_first=True)
            targets = targets.to(args.device)
            with torch.no_grad():
                outputs = log_softmax(model(inputs), dim=-1)
            if in_lens is None:
                in_lens = torch.tensor(
                    [
                        outputs.shape[1] * duration / max(durations)
                        for duration in durations
                    ],
                    dtype=torch.long,
                )
                outputs = outputs.transpose(0, 1)
            val_loss = criterion(outputs, targets, in_lens, out_lens)
            running_val_loss += val_loss
        avg_val_loss = running_val_loss / len(val_loader)
        val_decode = decode(model, args, args.val_json)
        
        print(
            "LOSS train {:.5f} valid {:.5f}, valid WER {:.2f}%".format(
                avg_train_loss, avg_val_loss, val_decode[4]
            )
        )

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            model_path = "checkpoints/{}/model_{}".format(timestamp, epoch + 1)
            torch.save(model.state_dict(), model_path)
    return model_path
