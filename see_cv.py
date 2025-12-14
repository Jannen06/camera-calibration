import numpy as np
import cv2 as cv
import glob
import os

print("Starting camera calibration script...")

# --- 1. SET UP CRITERIA AND OBJECT POINTS ---

# termination criteria
criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 30, 0.001)

# Define the size of the checkerboard (internal corners)
# We are looking for an 8x6 grid of internal corners
board_width = 8
board_height = 6
board_size = (board_width, board_height)

# Prepare object points, like (0,0,0), (1,0,0), (2,0,0) ....,(7,5,0)
# These are the 3D coordinates in the "real world"
objp = np.zeros((board_width * board_height, 3), np.float32)
# Create a grid of (x,y) coordinates
objp[:, :2] = np.mgrid[0:board_width, 0:board_height].T.reshape(-1, 2)

# Arrays to store object points and image points from all the images.
objpoints = [] # 3d point in real world space
imgpoints = [] # 2d points in image plane.
found_images = [] # Store names of images where corners were found

# --- 2. FIND IMAGES AND DETECT CORNERS ---

# CORRECTION 1: Broaden search to include jpg, jpeg, and png files
image_types = ('*.jpg', '*.jpeg', '*.png')
images = []
for file_type in image_types:
    images.extend(glob.glob(file_type))

if not images:
    print("Error: No images (*.jpg, *.jpeg, *.png) found in this folder.")
    print("Please add your calibration images to the same folder as this script.")
    exit()

print(f"Found {len(images)} images. Processing...")

for fname in images:
    img = cv.imread(fname)
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

    # Find the chess board corners
    ret, corners = cv.findChessboardCorners(gray, board_size, None)

    # If found, add object points, image points (after refining them)
    if ret == True:
        print(f"  - Found corners in: {fname}")
        objpoints.append(objp)
        
        # Refine the corner locations
        corners2 = cv.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        imgpoints.append(corners2)
        found_images.append(fname) # Save this image name for later

        # Draw and display the corners
        cv.drawChessboardCorners(img, board_size, corners2, ret)
        cv.imshow('Detected Corners', img)
        cv.waitKey(500) # Show image for 500ms
    else:
        print(f"  - Did not find corners in: {fname}")

cv.destroyAllWindows()

# --- 3. PERFORM CALIBRATION ---

# CORRECTION 2: Add check to ensure corners were actually found in at least one image
if not objpoints:
    print("\nError: Could not detect checkerboard corners in any images.")
    print("Calibration failed. Check your images and board_size settings.")
    exit()

print(f"\nPerforming calibration on {len(objpoints)} successful images...")

# Calibrate the camera
# This gives us the camera matrix (mtx), distortion coeffs (dist),
# and rotation (rvecs) and translation (tvecs) vectors
ret, mtx, dist, rvecs, tvecs = cv.calibrateCamera(objpoints, imgpoints, gray.shape[::-1], None, None)

if not ret:
    print("Calibration failed!")
    exit()

print("Calibration successful!")
print("\nCamera matrix (mtx):\n", mtx)
print("\nDistortion coefficients (dist):\n", dist)

# --- 4. SAVE RESULTS ---

# CORRECTION 3: Save filename is now consistent with the code (8x6 corners)
save_filename = "camera_calibration_8x6_corners.npz"
np.savez(save_filename, mtx=mtx, dist=dist, rvecs=rvecs, tvecs=tvecs)
print(f"\nCalibration results saved to: {save_filename}")

# --- 5. TEST UNDISTORTION ---

# CORRECTION 4: Test undistortion on the *last successful* image, not just the first one
if found_images:
    print(f"Testing undistortion on image: {found_images[-1]}")
    img = cv.imread(found_images[-1])
    h, w = img.shape[:2]
    
    # Get the "optimal" new camera matrix to manage how pixels are mapped
    newcameramtx, roi = cv.getOptimalNewCameraMatrix(mtx, dist, (w, h), 1, (w, h))

    # Undistort the image
    dst = cv.undistort(img, mtx, dist, None, newcameramtx)

    # Crop the image (optional, but removes black warped areas)
    x, y, w_crop, h_crop = roi
    dst = dst[y:y+h_crop, x:x+w_crop]

    # Show the original and undistorted images side-by-side
    combined_image = np.hstack((img, dst))
    cv.imshow('Original vs. Undistorted', combined_image)
    
    print("\nPress any key to exit.")
    cv.waitKey(0)
    
    # Save the undistorted image for review
    undistorted_filename = "undistorted_test_image.png"
    cv.imwrite(undistorted_filename, dst)
    print(f"Saved test undistorted image to: {undistorted_filename}")

cv.destroyAllWindows()