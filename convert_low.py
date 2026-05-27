## Low-light Synthesis Code, write from MBLLEN (http://bmvc2018.org/contents/papers/0700.pdf)
## By Cui: cui@mi.t.u-tokyo.ac.jp
'''这是一个Python程序文件，文件名是convert_low.py。该程序的功能是对输入路径中的图像进行低光照度处理，并将处理后的图像保存到输出路径中。该程序依赖于以下库：telnetlib、PIL、cv2、numpy、os、tqdm和argparse。
程序中定义了一个函数low_light_degradation，用于对图像进行低光照度退化处理。程序通过解析命令行参数获取输入路径和输出路径，创建输出路径，并遍历输入路径下的所有图像文件进行处理和保存。'''
from telnetlib import EXOPL
from PIL import Image
import cv2
from cv2 import imwrite
import numpy as np
import os
from tqdm import tqdm
import random
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--in_path', type=str, help="")
parser.add_argument('--out_path', type=str, help="")
config = parser.parse_args()

## Parameter Setting

exposure = 0.2  # exposure value, < 1.0   
gamma= 2.5  # gamma value, > 1.0     
noise = 0 # noise level 

def low_light_degradation(img, exposure, gamma, noise):
    sigma = 1e-3
    img = img
    noise = np.random.normal(0, noise/255.0, size=(img.shape[0], img.shape[1]))
    noise = np.stack([noise, noise, noise], axis=-1)

    # Low light transform
    img = ((img/255.0) ** gamma) * exposure + noise
    img = np.clip(img, 0, 1)
    return img*255.0


if __name__ == '__main__':

    input_path = config.in_path
    new_path = config.out_path

    os.makedirs(new_path, exist_ok=True)

    for file in tqdm(os.listdir(input_path)):
        img = cv2.imread(os.path.join(input_path, file))
        img_low = low_light_degradation(img, exposure, gamma, noise)
        cv2,imwrite(os.path.join(new_path, file), img_low)
        


