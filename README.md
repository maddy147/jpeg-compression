# JPEG Compression
This project implements JPEG Compression for 8-bit grayscale and 24-bit RGB images without chroma subsampling and huffman coding

## Functions

### 1. `JPEG_Encoder(img:np.ndarray,Q:int =  50) -> dict()`

**Description:** Function to perform JPEG encoding given a 24-bit RGB image or an 8-bit Grayscale Image and Quality factor (10 <= Q <= 100).

**Parameters:**
- `img`: Image as np.ndarray.
- `Q`: Quality Factor as int.

**Returns:**
- `result`: Dictionary containing encoded DC and AC symbols for each channel.

**Example:**
```
img = cv2.imread(IMG_PATH)
Q = 75
res = JPEG_Encoder(img,Q)

print(res['dc_Y']) # Prints the encoded DC symbols for Luminance Channel
```

## Helper Functions
### 1. `pad_img(img:np.ndarray) -> np.ndarray`

**Description:** Function to pad image to shape that is divisible by 8.

**Parameters:**
- `img`: Image as np.ndarray

**Returns:**
- `pad_img`: Padded image as np.ndarray.

### 2. `split_img(img:np.ndarray) -> [np.ndarray]`

**Description:** Split an image into 8 x 8 blocks.

**Parameters:**
- `img`: Image as np.ndarray

**Returns:**
- `lst`: List of np.ndarray of shape 8x8.

### 3. `rgb2ycbcr(img:np.ndarray) -> np.ndarray`

**Description:** Function to convert RGB image to YCbCr space.

**Parameters:**
- `img`: Image as np.ndarray

**Returns:**
- `ycbcr`:Image in YCbCr as np.ndarray.

### 4. `dct_1d(arr:np.ndarray) -> np.ndarray`

**Description:** Function to compute 1D - Discrete Cosine Transform of a given 1D array.

**Parameters:**
- `arr`: array as np.ndarray

**Returns:**
- `dct`: DCT coefficients as np.ndarray.

### 5. `dct_2d(img:np.ndarray) -> np.ndarray`

**Description:** Function to compute 2D - Discrete Cosine Transform of a given single channel image .

**Parameters:**
- `img`: Image as np.ndarray

**Returns:**
- `dct`: DCT coefficients as np.ndarray.

### 6. `quant_lum(lum:np.ndarray,Q:int = 50) -> np.ndarray`

**Description:** Function to Quantize given Luminance channel DCT coefficients according to given Quality factor.

**Parameters:**
- `lum`: Luminance DCT coefficients as np.ndarray.
- `Q`: Quality Factor as int.

**Returns:**
- `qdct`: Quantized Luminance DCT coefficients as np.ndarray.

### 7. `quant_chr(chrm:np.ndarray,Q:int = 50) -> np.ndarray`

**Description:** Function to Quantize given Chrominance channel DCT coefficients according to given Quality factor.

**Parameters:**
- `chrm`: Chrominance DCT coefficients as np.ndarray.
- `Q`: Quality Factor as int.

**Returns:**
- `qdct`: Quantized Chrominance DCT coefficients as np.ndarray.

### 7. `zigzag_order(mat:np.ndarray) -> np.ndarray`

**Description:** Function to find ZigZag ordering of given matrix.

**Parameters:**
- `mat`: Quantized DCT Coefficients as np.ndarray.

**Returns:**
- `res`: List of ZigZag Ordered Quantized DCT coefficients.

### 8. `_log2(num:float) -> float`

**Description:** Modified Logarithm to find number of bits required to endcode a value in binary.

**Parameters:**
- `num`: Value as float.

**Returns:**
- `res`: Number of bits required to encode num - 1.

### 9. `DC_encode(dc_coeff:[int]) -> [tuple]`

**Description:** Function to encode DC Coefficients.

**Parameters:**
- `dc_coeff`: List of DC Coefficients as int.

**Returns:**
- `op`: Encoded DC coefficients as list of tuples of int.

### 10. `AC_encode(ac_coeff:[int]) -> [tuple]`

**Description:** Function to encode AC Coefficients.

**Parameters:**
- `ac_coeff`: List of AC Coefficients as int.

**Returns:**
- `op`: Encoded AC coefficients as list of tuples of int.
