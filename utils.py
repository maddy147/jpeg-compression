import numpy as np
from collections import Counter

def pad_img(img:np.ndarray) -> np.ndarray:
    '''
    Function to pad image to shape that is divisible by 8 
    '''
    pad_height = int(np.ceil(img.shape[0] / 8) * 8  - img.shape[0])
    pad_width = int(np.ceil(img.shape[1] / 8) * 8  - img.shape[1])
    
    if( len(img.shape) == 2 ):        
        padd_img = np.pad(img,((0,pad_height),(0,pad_width)),mode = 'edge')
    
    else:
        ch1 = np.pad(img[:,:,0],((0,pad_height),(0,pad_width)),mode = 'edge')
        ch2 = np.pad(img[:,:,1],((0,pad_height),(0,pad_width)),mode = 'edge')
        ch3 = np.pad(img[:,:,2],((0,pad_height),(0,pad_width)),mode = 'edge')
        
        padd_img = np.stack((ch1,ch2,ch3),axis = -1)
    
    return padd_img
    

def split_img(img:np.ndarray) -> [np.ndarray]:
    '''
    Split an image into 8 x 8 blocks    
    '''
    M,N = img.shape[0],img.shape[1]
    if( M % 8 == 0 and N % 8 == 0):
        # m = M // 8 
        # n = N // 8
        lst = []
        for i in range(0,M,8):
            for j in range(0,N,8):
                lst.append(img[i:i+8,j:j+8])
    
    return lst

def rgb2ycbcr(img:np.ndarray) -> np.ndarray:
    '''
    Function to convert RGB image to YCbCr space  
    '''
    mat = np.array([[.299, .587, .114], [-.1687, -.3313, .5], [.5, -.4187, -.0813]])
    ycbcr = np.round(img.dot(mat.T))
    ycbcr[:,:,[1,2]] += 128
    
    return np.uint8(ycbcr)
    
def dct_1d(arr:np.ndarray) -> np.ndarray:
    '''
    Function to compute 1D - Discrete Cosine Transform of a given 1D array
    '''
    dct_coeff = np.zeros(arr.shape)
    N = arr.shape[0]
    
    for u in range(N):
        for x in range(N):
            dct_coeff[u] = dct_coeff[u] + (arr[x] * np.cos((2*x + 1)*u*np.pi/(2*N)))
        
        if(u == 0):
            dct_coeff[u] = np.sqrt(1/N)*dct_coeff[u]
        else:
            dct_coeff[u] = np.sqrt(2/N)*dct_coeff[u]
        
    return np.round(dct_coeff,8)

def dct_2d(img:np.ndarray) -> np.ndarray:
    '''
    Function to compute 2D - Discrete Cosine Transform of a given image
    '''
    
    dct_coeff = np.array([dct_1d(row) for row in img])
    dct_coeff = np.array([dct_1d(col) for col in dct_coeff.T])
    
    return np.round(dct_coeff)
        
def quant_lum(lum:np.ndarray,Q:int = 50) -> np.ndarray:
    '''
    Function to Quantize given Luminance channel DCT coefficients according to given Quality factor 
    '''
    
    # Quantization Matrix for Luminance with Q = 50
    Ql = np.array([[16,11,10,16,24,40,51,61],
                [12,12,14,19,26,58,60,55],
                [14,13,16,24,40,57,69,56],
                [14,17,22,29,51,87,80,62],
                [18,22,37,56,68,109,103,77],
                [24,35,55,64,81,104,113,92],
                [49,64,78,87,103,121,120,101],
                [72,92,95,98,112,100,103,99]])
    
    if (Q < 50):
        S = 5000/Q
    else:
        S = 200 - 2*Q
    Ql = (Ql*S + 50)/100
    Ql = np.floor(Ql).astype(int)
    Ql[Ql == 0] = 1
        
    return (lum/Ql).astype(int)
    
def quant_chr(chrm:np.ndarray,Q:int = 50) -> np.ndarray:
    '''
    Function to Quantize given Chrominance channel DCT coefficients according to given Quality factor 
    '''
    
    # Quantization Matrix for Chrominance with Q = 50
    Qc = np.array([[17,18,24,47,99,99,99,99],
               [18,21,26,66,99,99,99,99],
               [24,26,56,99,99,99,99,99],
               [47,66,99,99,99,99,99,99],
               [99,99,99,99,99,99,99,99],
               [99,99,99,99,99,99,99,99],
               [99,99,99,99,99,99,99,99],
               [99,99,99,99,99,99,99,99]])
    
    if (Q < 50):
        S = 5000/Q
    else:
        S = 200 - 2*Q
    Qc = (Qc*S + 50)/100
    Qc = np.floor(Qc).astype(int)
    Qc[Qc == 0] = 1
        
    return (chrm/Qc).astype(int)

def zigzag_order(mat:np.ndarray) -> np.ndarray:
    '''
    Function to find ZigZag ordering of given matrix
    '''
    M,N = mat.shape #M,N 
    res = []
    
    for k in range(M + N - 1):
        if k % 2 == 0:
            for i in range(min(k, M - 1), max(-1,k - N), -1):
                j = k - i
                res.append(mat[i][j])
        else:
            for i in range(max(0, k - N + 1), min(k + 1,M)):
                j = k - i
                res.append(mat[i][j])
    
    return res

def _log2(num:float) -> float:
    '''
    Modified Logarithm to find number of bits required to endcode a value in binary 
    '''
    if num == 0:
        return 0
    return np.log(np.abs(num))

def DC_encode(dc_coeff:[int]) -> [tuple]:
    '''
    Function to encode DC Coefficients
    '''
    res = [dc_coeff[i+1] - dc_coeff[i] for i in range(0,len(dc_coeff)-1)]
    res.insert(0,dc_coeff[0])
    
    # op = res
    
    op = [(int(np.floor(1 + _log2(res[i]))),res[i]) for i in range(len(res))]
      
    return op

def AC_encode(ac_coeff:[int]) -> [tuple]:
    '''
    Function to encode AC Coefficients
    '''
    ## Modify 
    
    res = []
    run_len = 0
    for i in range(len(ac_coeff)):
        if(ac_coeff[i] != 0):
            num_bits = int(np.floor(1 + _log2(ac_coeff[i])))
            while(run_len > 15):
                res.append(((15,0)))
                run_len = run_len - 15
                
            res.append(((run_len,num_bits),ac_coeff[i]))
            run_len = 0
        else:
            # if(run_len == 15):
                # res.append((run_len,0))
                # run_len = 0
            run_len = run_len + 1
            
    res.append((0,0))
    return res

# Optional Functions to decode jpeg
    
'''
def gen_prob(coeff : list) -> dict:
    cnts = Counter(coeff)
    
    prob = {k: v/len(coeff) for k,v in cnts.items()}
    
    return prob
    
def DC_decode(dc_enc:[int]):
    res = [dc_enc[0][1]]
    
    for i in range(0,len(dc_enc) - 1):
        res.append(res[i] + dc_enc[i+1][1])
    
    return res
    
def AC_decode(ac_enc:[int]):
    res = []
    for x in ac_enc:
        if( isinstance(x[0],tuple) ): 
            for i in range(x[0][0]):
                res.append(0)
            if(x[1] != 0):
                res.append(x[1])
    
    if(len(res) < 63):
        for i in range(63 - len(res)):
            res.append(0)
    
    return res

def inv_zigzag(coeff:[int]):
    N = int(len(coeff)**(0.5))
    res = np.zeros((N,N)).astype(int)

    k = 0
    
    i = 0
    j = 0
    
    while ( (i < N) and (j < N) ):
        if( (i + j) % 2 == 0):
            if( i == 0):
                res[i][j] = coeff[k]
                
                if( j == N):
                    i = i + 1 
                else:
                    j = j + 1
                
                k = k + 1
            elif( j == N - 1  and  i < N):
                res[i][j] = coeff[k]
                i = i + 1
                k = k + 1
            elif( i > 0 and j < N - 1):
                res[i][j] = coeff[k]
                i = i - 1
                j = j + 1
                k = k + 1
        else:
            if(i == N - 1 and j <= N - 1):
                res[i][j] = coeff[k]
                j = j + 1
                k = k + 1
            elif(j == 0):
                res[i][j] = coeff[k]
                if( i == N - 1):
                    j = j + 1
                else:
                    i = i + 1
                k = k + 1
            elif( i < N - 1  and j>0):
                res[i][j] = coeff[k]
                i = i + 1
                j = j - 1
                k = k + 1
        
        if( i == N - 1 and j == N - 1):
            res[i][j] = coeff[k]
            break    
    
    return res
  
def de_quant_lum(coeff:np.ndarray,Q:int = 50) -> np.ndarray:
    Ql = np.array([[16,11,10,16,24,40,51,61],
                [12,12,14,19,26,58,60,55],
                [14,13,16,24,40,57,69,56],
                [14,17,22,29,51,87,80,62],
                [18,22,37,56,68,109,103,77],
                [24,35,55,64,81,104,113,92],
                [49,64,78,87,103,121,120,101],
                [72,92,95,98,112,100,103,99]])
    
    if (Q < 50):
        S = 5000/Q
    else:
        S = 200 - 2*Q
    Ql = (Ql*S + 50)/100
    Ql = np.floor(Ql).astype(int)
    Ql[Ql == 0] = 1
    
    return (coeff*Ql).astype(int)

def de_quant_chr(coeff:np.ndarray,Q:int = 50) -> np.ndarray:
    Qc = np.array([[17,18,24,47,99,99,99,99],
               [18,21,26,66,99,99,99,99],
               [24,26,56,99,99,99,99,99],
               [47,66,99,99,99,99,99,99],
               [99,99,99,99,99,99,99,99],
               [99,99,99,99,99,99,99,99],
               [99,99,99,99,99,99,99,99],
               [99,99,99,99,99,99,99,99]])
    
    if (Q < 50):
        S = 5000/Q
    else:
        S = 200 - 2*Q
    Qc = (Qc*S + 50)/100
    Qc = np.floor(Qc).astype(int)
    Qc[Qc == 0] = 1
        
    return (coeff*Qc).astype(int)
  
def idct_1d(coeff:[int]):
    N = len(coeff)
    arr = np.zeros(N)
    
    for x in range(N):
        for u in range(N):
            if u == 0:
                arr[x] = arr[x] + (np.sqrt(1/N)*coeff[u]*np.cos((2*x + 1)*u*np.pi/(2*N)))
            else:
                arr[x] = arr[x] + (np.sqrt(2/N)*coeff[u]*np.cos((2*x + 1)*u*np.pi/(2*N)))
    
    return np.round(arr,8)

def idct_2d(coeff:np.ndarray) -> np.ndarray:    
    img = np.array([idct_1d(row) for row in coeff])
    img = np.array([idct_1d(col) for col in img.T])
    
    return np.round(img)

def ycbcr2rgb(img):
    mat = np.array([[1, 0, 1.402], [1, -0.34414, -.71414], [1, 1.772, 0]])
    rgb = img.astype(np.float32)
    rgb[:,:,[1,2]] -= 128
    rgb = rgb.dot(mat.T)
    np.putmask(rgb, rgb > 255, 255)
    np.putmask(rgb, rgb < 0, 0)
    return np.uint8(rgb)
'''