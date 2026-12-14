

import argparse
from pathlib import Path
from torch.utils.data import DataLoader


from Segmentation.old.dataset import CUB200


def args_parser():
    parser = argparse.ArgumentParser(description='CUB-200-2011 Dataset Processing')
    parser.add_argument('--data_dir', type=str, default='/home/exouser/Dataset/', help='Path to the CUB-200-2011 dataset directory')
    parser.add_argument('--output_dir', type=str, default='/home/exouser/ProcessedData/', help='Directory to save processed data')

    # Amp + Clip Grad Norm
    parser.add_argument('--use_amp', action='store_true', help='Use Automatic Mixed Precision')
    parser.add_argument('--clip_grad_norm', type=float, default=None, help='Max norm for gradient clipping. Set to None to disable.')
    parser.add_argument('--device', type=str, default='cuda', help='Device to use for training (e.g., "cuda" or "cpu")')

    # Convolutional Linear Attention Parameters 
    
    return parser 
    

def main(args):

    train_dataset = CUB200(data_dir=args.data_dir, transform=(None, None), train=args.train)
    test_dataset = CUB200(data_dir=args.data_dir, transform=(None, None), train=not args.train)

    trainloader = DataLoader(train_dataset, batch_size=1, shuffle=True)
    testloader = DataLoader(test_dataset, batch_size=1, shuffle=False)
    
    

    

if __name__ == '__main__': 
    parser = argparse.ArgumentParser(description="Convolutional Nearest Neighbors Attention", parents=[args_parser()])
    args = parser.parse_args()
    main(args)
