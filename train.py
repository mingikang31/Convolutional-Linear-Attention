import torch 
import torch.nn as nn 
import torch.nn.functional as F


def Train_Eval_CUB200(args, model, train_loader, test_loader):
    device = args.device 

    
     