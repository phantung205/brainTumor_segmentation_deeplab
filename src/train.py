import torch
from src import config,dataset
import argparse
from torch.optim import SGD
import os
import shutil
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from tqdm.autonotebook import tqdm
from torchmetrics.classification import MulticlassAccuracy,MulticlassJaccardIndex

def get_args():
    parser = argparse.ArgumentParser(description="train deeplab v3")
    parser.add_argument("--path_image","-p",type=str,default=config.data_preprocessed,help="path data image")
    parser.add_argument("--batch_size","-b",type=int,default=config.batch_size,help="number batch size")
    parser.add_argument("--num_epochs", "-n", type=int, default=config.num_epoch, help="Number of epochs")
    parser.add_argument("--image_size","-i",type=int,default=config.image_size,help="number image size")
    parser.add_argument("--learning_rate","-l",type=float,default=config.learning_rate,help="number learning rate")
    parser.add_argument("--momentum","-m",type=float,default=config.momentum,help="number momentum")
    parser.add_argument("--log_folder", "-t", type=str, default=config.tensorboard, help="path to generated tensorboard")
    parser.add_argument("--trained_models", "-c", type=str, default=config.model, help="path to save checkpoint")
    parser.add_argument("--saved_checkpoint", "-o", type=str, default=None, help="continue from this checkpoint")
    args = parser.parse_args()
    return args

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_dataloader, test_dataloader = dataset.brain_tumor_dataloader(root=args.path_image,batch_size=args.batch_size,image_size=args.image_size)

    model = torch.hub.load('pytorch/vision:v0.10.0', 'deeplabv3_mobilenet_v3_large', pretrained=True)
    model.classifier[4] = torch.nn.Conv2d(
        256,
        len(config.classes),
        kernel_size=1
    )
    model = model.to(device)

    optimizer = SGD(params=model.parameters(),lr=args.learning_rate,momentum=args.momentum)
    criterion = torch.nn.CrossEntropyLoss()

    if not os.path.isdir(args.trained_models):
        os.makedirs(args.trained_models)

    if  os.path.isdir(args.log_folder):
        shutil.rmtree(args.log_folder)

    writer = SummaryWriter(args.log_folder)

    num_iters_per_epoch = len(train_dataloader)

    # load epoch old
    if args.saved_checkpoint:
        checkpoint = torch.load(args.saved_checkpoint)
        start_epoch = checkpoint["epoch"]
        best_acc = checkpoint["best_acc"]
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
    else:
        start_epoch = 0
        best_acc = 0

    acc_metric = MulticlassAccuracy(num_classes=len(config.classes)).to(device)
    mIOU_metric = MulticlassJaccardIndex(num_classes=len(config.classes)).to(device)

    for epoch in range(start_epoch,args.num_epochs):
        model.train()
        progress_bar = tqdm(train_dataloader,colour="green")
        all_losses = []
        for iter,(images,targets) in enumerate(progress_bar):
            images = images.to(device)
            targets = targets.to(device)
            result = model(images)
            output = result["out"]
            loss = criterion(output,targets)
            all_losses.append(loss.item())
            avg_loss = np.mean(all_losses)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            progress_bar.set_description("Epoch: {}/{} . loss: {:0.4f}".format(epoch+1,args.num_epochs,avg_loss))
            writer.add_scalar("train/loss",avg_loss,epoch*num_iters_per_epoch+iter)


        model.eval()
        acc_metric.reset()
        mIOU_metric.reset()
        with torch.no_grad():
            for images, targets in tqdm(test_dataloader):
                images = images.to(device)
                targets = targets.to(device)
                output = model(images)["out"]
                acc_metric.update(output, targets)
                mIOU_metric.update(output, targets)

        avg_acc = acc_metric.compute().item()
        avg_mIOU = mIOU_metric.compute().item()
        print("Accuracy: {:0.4f}. mIOU: {:0.4f}".format(avg_acc, avg_mIOU))
        writer.add_scalar("test/Accuaracy", avg_acc, epoch)
        writer.add_scalar("test/mIOU", avg_mIOU, epoch)

        # save last model ,learning rate ,epochs
        checkpoint = {
            "epoch": epoch + 1,
            "best_acc": avg_acc,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict()
        }
        torch.save(checkpoint, "{}/last_cnn.pt".format(args.trained_models))
        # save best model ,learning rate ,epochs
        if avg_acc > best_acc:
            checkpoint = {
                "epoch": epoch + 1,
                "best_acc": avg_acc,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict()
            }
            torch.save(checkpoint, "{}/best_cnn.pt".format(args.trained_models))
            best_acc = avg_acc


if __name__ == '__main__':
    args = get_args()
    train(args)

