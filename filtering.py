""" Module providing a function appling given filter on image """
import numpy as np

def apply_filter(image: np.array, kernel: np.array) -> np.array:
    """ Apply given filter on image """
    # A given image has to have either 2 (grayscale) or 3 (RGB) dimensions
    assert image.ndim in [2, 3]
    # A given filter has to be 2 dimensional and square
    assert kernel.ndim == 2
    assert kernel.shape[0] == kernel.shape[1]
    # RGB
    if image.ndim == 3:
        # Convert RGB image to CHW format array (therefore, 1 matrix for each channel R, G, B)
        image = np.moveaxis(image,-1,0)
    # Grayscale
    else:
        # Add new axis for automatization purposes
        image = image[np.newaxis,...]
    # Blank image
    new_image = np.zeros_like(image)
    # For each color channel
    for dim in range(image.shape[0]):
        img = image[dim]
        # Compute how much to enlarge the matrix
        padding = kernel.shape[0]//2
        # Create super_matrix (padded with zeros)
        super_matrix = np.pad(img, padding, mode='constant', constant_values=0)
        # Create sliding window view
        # (how many times kernel will fit into super_matrix)
        windows = np.lib.stride_tricks.sliding_window_view(super_matrix, kernel.shape)
        # Perform element-wise multiplication with the kernel and sum over the windowed area
        result = np.tensordot(windows, kernel, axes=((2, 3), (0, 1)))
        # Slice image (in case of even-sized kernel)
        # No effect for odd-sized kernel
        result = result[0:img.shape[0],0:img.shape[1]]
        # Store the result for this channel
        new_image[dim] = result
    # RGB
    if image.shape[0] == 3:
        # Convert RGB image back to HWC format array
        new_image = np.moveaxis(new_image,0,-1)
    # Grayscale
    else:
        # delete the axis for automatization purposes
        new_image = new_image.squeeze()
    return new_image
