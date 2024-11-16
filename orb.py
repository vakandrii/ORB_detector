"""Implementation of parts of the ORB (Oriented FAST and Rotated BRIEF) pipeline"""
from typing import List
from typing import Tuple
import math
import cv2
import numpy as np
from utils import apply_gaussian_2d
from filtering import apply_filter # To apply Sobel operator (hw02)


FAST_CIRCLE_RADIUS = 3
FAST_ROW_OFFSETS = [-3, -3, -2, -1, 0, 1, 2, 3, 3,  3,  2,  1,  0, -1, -2, -3]
FAST_COL_OFFSETS = [ 0,  1,  2,  3, 3, 3, 2, 1, 0, -1, -2, -3, -3, -3, -2, -1]
FAST_FIRST_TEST_INDICES = [0, 4, 8, 12]
FAST_FIRST_TEST_THRESHOLD = 3
FAST_SECOND_TEST_THRESHOLD = 12


def get_bresenham_circle(x: int, y: int) -> List[Tuple[int, int]]:
    """Compute Bresenham circle for given pixel

    Args:
        x (int): x-coordinate of a pixel
        y (int): y-coordinate of a pixel

    Returns:
        List[Tuple[int, int]]: cordinates of pixels in Bresenham circle
    """
    # Fast compute of bresenham circle for pixel
    bresenham_circle = [(x+FAST_ROW_OFFSETS[i], y+FAST_COL_OFFSETS[i]) for i in range(len(FAST_ROW_OFFSETS))]
    return bresenham_circle

def create_pyramid(
    img: np.ndarray, n_pyr_layers: int, downscale_factor: float = 1.2
) -> List[np.ndarray]:
    """
    Creates multi-scale image pyramid.

    Parameters
    ----------
    img : np.ndarray
        Gray-scaled input image.
    n_pyr_layers : int
        Number of layers in the pyramid.
    downscale_factor: float
        Downscaling performed between successive pyramid layers.

    Returns
    -------
    pyr : List[np.ndarray]
        Pyramid of scaled images.
    """
    pyr = [img]
    height, width = img.shape

    for i in range(1, n_pyr_layers):
        new_width = math.ceil(width / (downscale_factor ** i))
        new_height = math.ceil(height / (downscale_factor ** i))
        downscaled_img = cv2.resize(img, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
        pyr.append(downscaled_img)

    return pyr


# not necessary to implement, see README
def get_first_test_mask(
    img_level: np.ndarray, threshold: int, border: int
) -> np.ndarray:
    """
    Returns the mask from the first FAST test (FAST_FIRST_TEST_INDICES).

    Parameters
    ----------
    img_level : np.ndarray
        Image at the given level of the image pyramid.
    threshold : int
        Intensity by which tested pixel should differ from the pixels on its Bresenham circle.
    border: int
        Number of rows/columns at the image border where no keypoints should be reported.

    Returns
    -------
    mask : np.ndarray
        Boolean mask with True values at pixels which pass the first FAST test.
    """
    img_level = img_level.astype(int)
    img_level_shape = img_level.shape
    mask = np.zeros_like(img_level, dtype=bool)
    for x in range(border, img_level_shape[0] - border):
        for y in range(border, img_level_shape[1] - border):
            # Fast check with 4 pixels
            if x >= FAST_CIRCLE_RADIUS and y >= FAST_CIRCLE_RADIUS:
                bresenham_circle = get_bresenham_circle(x,y)
                # At least 3 pixels should pass the intensity check
                bright_passed = 0
                dark_passed = 0
                for i in FAST_FIRST_TEST_INDICES:
                    if img_level[x,y] < img_level[bresenham_circle[i]] - threshold:
                        dark_passed += 1
                    elif img_level[x,y] > img_level[bresenham_circle[i]] + threshold:
                        bright_passed += 1
                if dark_passed >= FAST_FIRST_TEST_THRESHOLD or bright_passed >= FAST_FIRST_TEST_THRESHOLD:
                    mask[x,y] = np.True_
    return mask


# not necessary to implement, see README
def get_second_test_mask(
    img_level: np.ndarray,
    first_test_mask: np.ndarray,
    threshold: int,
) -> np.ndarray:
    """
    Returns the mask from the second FAST test (FAST_FIRST_TEST_INDICES).
    HINT: test only at those points which already passed the first test (first_test_mask).

    Parameters
    ----------
    img_level : np.ndarray
        Image at the given level of the image pyramid.
    first_test_mask: np.ndarray
        Boolean mask for the first test, which was created by get_first_test_mask().
    threshold : int
        Intensity by which tested pixel should differ from the pixels on its Bresenham circle.

    Returns
    -------
    mask : np.ndarray
        Boolean mask with True values at pixels which pass the second FAST test.
    """
    img_level = img_level.astype(int)
    mask = first_test_mask.copy()
    for x in range(mask.shape[0]):
        for y in range(mask.shape[1]):
            # Check those who passed first test
            if mask[x,y] is np.True_:
                bresenham_circle = get_bresenham_circle(x,y)
                # At least 12 pixels should pass the intensity check
                bright_passed = 0
                dark_passed = 0
                for i in range(16):
                    if img_level[x,y] < img_level[bresenham_circle[i]] - threshold:
                        dark_passed += 1
                    elif img_level[x,y] > img_level[bresenham_circle[i]] + threshold:
                        bright_passed += 1
                if dark_passed >= FAST_SECOND_TEST_THRESHOLD or bright_passed >= FAST_SECOND_TEST_THRESHOLD:
                    mask[x,y] = np.True_
                else:
                    mask[x,y] = np.False_
    return mask


def calculate_kp_scores(
    img_level: np.ndarray,
    keypoints: List[Tuple[int, int]],
) -> List[int]:
    """
    Calculates FAST score for initial keypoints.

    Parameters
    ----------
    img_level : np.ndarray
        Image at the given level of the image pyramid.
    keypoints: List[Tuple[int, int]]
        Tentative keypoints detected by FAST algorithm.

    Returns
    -------
    scores : List[int]
        Scores for the tentative keypoints.
    """
    img_level = img_level.astype(int)
    scores = []
    for x,y in keypoints:
        bresenham_circle = get_bresenham_circle(x,y)
        min_list = []
        while len(min_list) < 16:
            tmp = []
            # For first 9 pixels in circle
            for i in range(9):
                img_central_point = img_level[x,y]
                img_circle_point = img_level[bresenham_circle[i][0],bresenham_circle[i][1]]
                tmp.append(abs(img_central_point - img_circle_point))
            min_list.append( min(tmp) )
            # Roll array of tuples to the next nine
            bresenham_circle = np.roll(a=bresenham_circle,shift=1,axis=0)
        scores.append(int(max(min_list)))
    return scores


def detect_keypoints(
    img_level: np.ndarray,
    threshold: int,
    border: int = 0,
) -> Tuple[List[Tuple[int, int]], List[int]]:
    """
    Creates the initial keypoints list.

    Scans the image at the given pyramid level and detects the unfiltered FAST keypoints,
    which are upscaled according to the current level index.

    Parameters
    ----------
    img_level : np.ndarray
        Image at the given level of the image pyramid.
    threshold : int
        Intensity by which tested pixel should differ from the pixels on its Bresenham circle.
    border: int
        Number of rows/columns at the image border where no keypoints should be reported.

    Returns
    -------
    keypoints : List[Tuple[int, int]]
        Initial FAST keypoints as tuples of (row_idx, col_idx).
    scores: List[int]
        Corresponding scores calculate with calculate_kp_scores().
    """
    border = max(border, FAST_CIRCLE_RADIUS)
    keypoints, scores = [], []
    mask_1 = get_first_test_mask(img_level,threshold,border)
    mask_2 = get_second_test_mask(img_level,mask_1,threshold)
    # Secure no off-image indexes
    keypoints = [(x,y)
                 for x in range(border, mask_2.shape[0] - border)
                 for y in range(border, mask_2.shape[1] - border)
                 if mask_2[x,y] is np.True_]
    scores = calculate_kp_scores(img_level,keypoints)
    return keypoints, scores


def get_x_derivative(img: np.ndarray) -> np.ndarray:
    """
    Calculates x-derivative by applying separable Sobel filter.
    HINT: np.pad()

    Parameters
    ----------
    img : np.ndarray
        Gray-scaled input image.

    Returns
    -------
    result : np.ndarray
        X-derivative of the input image.
    """
    img = img.astype(int)
    # Sobel operator for X derivative
    kernel_x = np.array([[1, 2, 1]]).T @ np.array([[1, 0, -1]])
    result = apply_filter(img.copy(),kernel_x)
    # Set first and last columns to 0
    result[:, [0,-1]] = 0
    # Set first and last rows to 0
    result[[0,-1], :] = 0
    result = -result
    return result


def get_y_derivative(img: np.ndarray) -> np.ndarray:
    """
    Calculates y-derivative by applying separable Sobel filter.
    HINT: np.pad()

    Parameters
    ----------
    img : np.ndarray
        Gray-scaled input image.

    Returns
    -------
    result : np.ndarray
        Y-derivative of the input image.
    """
    img = img.astype(int)
    # Sobel operator for Y derivative
    kernel_y = np.array([[1, 0, -1]]).T @ np.array([[1, 2, 1]])
    result = apply_filter(img.copy(),kernel_y)
    # Set first and last columns to 0
    result[:, [0,-1]] = 0
    # Set first and last rows to 0
    result[[0,-1], :] = 0
    result = -result
    return result


def get_harris_response(img: np.ndarray) -> np.ndarray:
    """
    Calculates the Harris response.

    Calculates ixx, ixy and iyy from x and y-derivatives with Gaussian
    windowing (apply_gaussian_2d(data=..., sigma=1.0) from the utils.py). Then, uses the
    computed matrices to calculate the determinant and trace of the second-
    moment matrix. From it, calculates the final Harris response.

    Parameters
    ----------
    img : np.ndarray
        Gray-scaled input image.

    Returns
    -------
    harris_response : np.ndarray
        Harris response of the input image.
    """
    dx, dy = get_x_derivative(img), get_y_derivative(img)
    dx, dy = dx.astype(float) / 255.0, dy.astype(float) / 255.0
    ixx = apply_gaussian_2d(data=dx*dx, sigma=1.0)
    ixy = apply_gaussian_2d(data=dx*dy, sigma=1.0)
    iyy = apply_gaussian_2d(data=dy*dy, sigma=1.0)
    # Compute determinant and trace
    det_a = ixx * iyy - ixy**2
    trace_a = ixx + iyy
    # Harris response
    k = 0.05
    harris_response = det_a - k * (trace_a**2)
    return harris_response


def filter_keypoints(
    img: np.ndarray, keypoints: List[Tuple[int, int]], n_max_level: int
) -> List[Tuple[int, int]]:
    """
    Filters keypoints by Harris response.

    Iterates the detected keypoints for the given level. Sorts those keypoints
    by their Harris response in the descending order. Then, takes only the
    n_max_level top keypoints.

     Parameters
    ----------
    img : np.ndarray
        Gray-scaled input image.
    keypoints : List[Tuple[int, int]]
        Initial FAST keypoints.
    n_max_level : int
        Maximal number of keypoints for a single pyramid level.

    Returns
    -------
    filtered_keypoints : List[Tuple[int, int]]
        Filtered FAST keypoints.
    """
    harris_response = get_harris_response(img)
    filtered_keypoints = sorted(keypoints,key=lambda x: harris_response[x[0],x[1]],reverse=True)[:n_max_level]
    return filtered_keypoints


def fast(
    *,
    img: np.ndarray,
    threshold: int = 20,
    n_pyr_levels: int = 8,
    downscale_factor: float = 1.2,
    n_max_features: int = 500,
    border: int = 0
) -> List[List[Tuple[int, int]]]:
    """
    Applies the modified FAST detector.

    Parameters
    ----------
    img : np.ndarray
        Gray-scaled input image.
    threshold: int
        Absolute intensity threshold for FAST detector.
    n_pyr_levels : int
        Number of layers in the image pyramid.
    downscale_factor: float
        Downscaling performed between successive pyramid layers.
    n_max_features : int
        Total maximal number of keypoints.
    """
    pyr = create_pyramid(img, n_pyr_levels, downscale_factor)
    keypoints_pyr = []
    # Adapt Nmax for each level
    factor = 1.0 / downscale_factor
    n_max_level, n_sum_levels = [], 0
    n_per_level = n_max_features * (1 - factor) / (1 - factor**n_pyr_levels)
    for level in range(n_pyr_levels):
        n_max_level.append(int(n_per_level))
        n_sum_levels += n_max_level[-1]
        n_per_level *= factor
    n_max_level[-1] = max(n_max_features - n_sum_levels, 0)
    for level, img_level in enumerate(pyr):
        keypoints, scores = detect_keypoints(img_level, threshold, border=border)
        idxs = np.argsort(scores)[::-1]
        keypoints = np.asarray(keypoints)[idxs][: 2 * n_max_level[level]].tolist()
        keypoints = filter_keypoints(img_level, keypoints, n_max_level[level])
        upscale_factor = downscale_factor**level
        keypoints = [
            (int(x * upscale_factor), int(y * upscale_factor)) for (x, y) in keypoints
        ]
        keypoints_pyr.append(keypoints)
    return keypoints_pyr
