from utils import *
import numpy as np
import matplotlib.pyplot as plt
import cv2
from collections import Counter
import sys
import pickle

def JPEG_Encoder(img:np.ndarray,Q:int =  50) -> dict:
    '''
    Function to perform JPEG encoding given a 24-bit RGB image or an 8-bit Grayscale Image and Quality factor (10 <= Q <= 100)    
    '''
    
    # Pad Image to make image shape divisible by 8
    img = pad_img(img)
        
    # Level Shifting  
    img = img - 128
        
    # Split into 8x8 blocks
    blk_lst = split_img(img)
    
    # Handle Grayscale Image
    if( len(img.shape) == 2):
        # Compute quantized dct for all 8x8 blocks 
        q_dct_lst = [quant_lum(dct_2d(blk),Q) for blk in blk_lst]

        # Zig-Zag ordering of Quantized Coefficients 
        zz_ord_lst = [zigzag_order(q_dct) for q_dct in q_dct_lst]

        # DC encoding 
        dc_enc_lst = DC_encode([zz_ord_lst[i][0] for i in range(len(zz_ord_lst))])
        
        # AC encoding
        ac_enc_lst = [AC_encode(zz_ord_lst[i][1:]) for i in range(len(zz_ord_lst))]
       
        result = dict()

        result['dc'] = dc_enc_lst
        result['ac'] = ac_enc_lst
        
        return result
        
    
    # Handling RGB image 
    else:
        # Compute quantized dct for all 8x8 blocks separately for Luminance and Chrominance channels
        q_dct_Y  = [quant_lum(dct_2d(rgb2ycbcr(blk)[:,:,0]),Q) for blk in blk_lst]
        q_dct_Cb = [quant_chr(dct_2d(rgb2ycbcr(blk)[:,:,1]),Q) for blk in blk_lst]
        q_dct_Cr = [quant_chr(dct_2d(rgb2ycbcr(blk)[:,:,2]),Q) for blk in blk_lst]
        
        # Zig-Zag ordering of Quantized DCT Coefficients for each channel
        zz_Y = [zigzag_order(q_dct) for q_dct in q_dct_Y]
        zz_Cb = [zigzag_order(q_dct) for q_dct in q_dct_Cb]
        zz_Cr = [zigzag_order(q_dct) for q_dct in q_dct_Cr]
        
        # DC encoding
        dc_enc_Y  = DC_encode([zz_Y[i][0] for i in range(len(zz_Y))])
        dc_enc_Cb = DC_encode([zz_Cb[i][0] for i in range(len(zz_Cb))])
        dc_enc_Cr = DC_encode([zz_Cr[i][0] for i in range(len(zz_Cr))])
        
        # AC encoding
        ac_enc_Y  = [AC_encode(zz_Y[i][1:]) for i in range(len(zz_Y))]
        ac_enc_Cb = [AC_encode(zz_Cb[i][1:]) for i in range(len(zz_Cb))]
        ac_enc_Cr = [AC_encode(zz_Cr[i][1:]) for i in range(len(zz_Cr))]
        
        result = dict()
        
        result['dc_Y'] = dc_enc_Y
        result['dc_Cb'] = dc_enc_Cb
        result['dc_Cr'] = dc_enc_Cr
        
        result['ac_Y'] = ac_enc_Y
        result['ac_Cb'] = ac_enc_Cb
        result['ac_Cr'] = ac_enc_Cr
        
        return result
    
fldr_path = r"D:\acad pg\IVP Lab\mini proj\code\images\\"
file_names = ["Untitled.png","jpeg422jfif.jpg","jpeg420exif.jpg","jpeg400jfif.jpg"]
file_ = file_names[0]

img = cv2.imread(fldr_path+file_names[0],cv2.IMREAD_GRAYSCALE)
# img = cv2.imread(fldr_path+file_,cv2.IMREAD_UNCHANGED)
quality_factor = 50

res = JPEG_Encoder(img,quality_factor)

# print(sys.getsizeof(img))
# print(sys.getsizeof(res))

# with open('{}_color_{}.pickle'.format(file_,quality_factor), 'wb') as handle:
    # pickle.dump(res, handle, protocol=pickle.HIGHEST_PROTOCOL)

# print(res)
# print(res.keys())
