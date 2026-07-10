

import argparse
from pathlib import Path
from torch.utils.data import DataLoader


from dataset import CUB200


def args_parser():
    parser = argparse.ArgumentParser(description='CUB-200-2011 Dataset Processing')
    parser.add_argument('--data_dir', type=str, default='/home/exouser/Dataset/', help='Path to the CUB-200-2011 dataset directory')
    parser.add_argument('--output_dir', type=str, default='/home/exouser/ProcessedData/', help='Directory to save processed data')
    parser.add_argument('--train', action='store_true', help='Process training data if set, otherwise process test data')
    return parser.parse_args()

def main(args):

    train_dataset = CUB200(data_dir=args.data_dir, transform=(None, None), train=args.train)
    test_dataset = CUB200(data_dir=args.data_dir, transform=(None, None), train=not args.train)

    trainloader = DataLoader(train_dataset, batch_size=1, shuffle=True)
    testloader = DataLoader(test_dataset, batch_size=1, shuffle=False)
    
    

    

if __name__ == '__main__': 
    parser = argparse.ArgumentParser(description="Convolutional Nearest Neighbors Attention", parents=[args_parser()])
    args = parser.parse_args()
    main(args)
