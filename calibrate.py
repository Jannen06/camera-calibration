import numpy as np
import cv2 as cv
import glob
import os

print("Starting camera calibration script...")


# Define the size of the checkerboard (internal corners)
board_width = 8
board_height = 6
board_size = (board_width, board_height)

# folder containing calibration images
IMAGE_FOLDER = "SEE/" 



# Termination criteria for corner refinement
criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 30, 0.001)

# Prepare object points (3D points in real-world space)
objp = np.zeros((board_width * board_height, 3), np.float32)
objp[:, :2] = np.mgrid[0:board_width, 0:board_height].T.reshape(-1, 2)

# Arrays to store object points and image points from all the images.
objpoints = [] # 3D points in real world space
imgpoints = [] # 2D points in image plane
found_images = [] # Store names of images where corners were found
image_size = None # Store the image dimensions


# Find all images (jpg, jpeg, png) in the specified folder
image_types = ('*.jpg', '*.jpeg', '*.png')
images = []
for file_type in image_types:
    images.extend(glob.glob(os.path.join(IMAGE_FOLDER, file_type)))

if not images:
    print(f"Error: No images (*.jpg, *.jpeg, *.png) found in folder: '{IMAGE_FOLDER}'")
    print("Please add your calibration images to that folder.")
    exit()

print(f"Found {len(images)} images. Processing...")

for fname in images:
    img = cv.imread(fname)
    if img is None:
        print(f"  - Warning: Could not read image {fname}")
        continue

    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    
    if image_size is None:
        image_size = gray.shape[::-1] # (width, height)

    ret, corners = cv.findChessboardCorners(gray, board_size, None)

    if ret == True:
        print(f"  - Found corners in: {fname}")
        objpoints.append(objp)
        
        corners2 = cv.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        imgpoints.append(corners2)
        found_images.append(fname) 

        # Draw and display the corners (optional, good for debugging)
        # cv.drawChessboardCorners(img, board_size, corners2, ret)
        # cv.imshow('Detected Corners', img)
        # cv.waitKey(500) # Show image for 500ms
    else:
        print(f"  - Did not find corners in: {fname}")

# cv.destroyAllWindows() # Keep this commented out if you want the debug window to run faster


if not objpoints:
    print("\nError: Could not detect checkerboard corners in any images.")
    print("Calibration failed. Check your images, IMAGE_FOLDER, and board_size settings.")
    exit()

# Use the last valid image size (they should all be the same)
if image_size is None:
    print("\nError: Could not determine image size.")
    exit()
    
print(f"\nPerforming calibration on {len(objpoints)} successful images...")

ret, mtx, dist, rvecs, tvecs = cv.calibrateCamera(objpoints, imgpoints, image_size, None, None)

if not ret:
    print("Calibration failed!")
    exit()

print("Calibration successful!")
print(f"\nOverall Reprojection Error (RMS): {ret}")
print("\nCamera matrix (mtx):\n", mtx)
print(f"  fx (focal length x): {mtx[0,0]}")
print(f"  fy (focal length y): {mtx[1,1]}")
print(f"  cx (principal point x): {mtx[0,2]}")
print(f"  cy (principal point y): {mtx[1,2]}")
print("\nDistortion coefficients (dist):\n", dist)
print("  (k1, k2, p1, p2, k3)")
print("--------------------------------------------------------")
print(f"tvec : {tvecs[0]} , \nrvecs : {rvecs[0]}")




save_filename = f"camera_calibration_{board_width}x{board_height}_corners.npz"
np.savez(save_filename, mtx=mtx, dist=dist, rvecs=rvecs, tvecs=tvecs)
print(f"\nCalibration results saved to: {save_filename}")



def draw_grid(img, line_spacing=100, color=(0, 0, 255), thickness=1):
    """
    Draws a grid on the image in-place.
    'line_spacing' is in pixels.
    """
    h, w = img.shape[:2]
    
    # Draw vertical lines
    for x in range(line_spacing, w, line_spacing):
        cv.line(img, (x, 0), (x, h), color, thickness)
        
    # Draw horizontal lines
    for y in range(line_spacing, h, line_spacing):
        cv.line(img, (0, y), (w, y), color, thickness)
    return img
# --- END OF NEW FUNCTION ---


if found_images:
    # This 'alpha' parameter controls how the undistorted image is scaled.
    # alpha = 1.0: Keeps all original pixels, but creates black 'empty' areas.
    #              The 'roi' (Region of Interest) is used to crop these out.
    #              This is what you have now.
    # alpha = 0.0: Zooms in and crops the image to show *only* valid pixels.
    #              You will lose the outer edges, but there will be no black bars.
    #
    # Try changing this value between 1.0 and 0.0 to see the effect.
    UNDISTORT_ALPHA = 1.0

    print(f"\nTesting undistortion on image: {found_images[-1]}")
    img = cv.imread(found_images[-1])
    h, w = img.shape[:2]
    
    print(f"Using alpha = {UNDISTORT_ALPHA} for undistortion scaling.")
    newcameramtx, roi = cv.getOptimalNewCameraMatrix(mtx, dist, (w, h), UNDISTORT_ALPHA, (w, h))

    # Undistort
    dst = cv.undistort(img, mtx, dist, None, newcameramtx)

    # --- NEW: DRAW GRID ON UNDISTORTED IMAGE ---
    # We draw on 'dst' (the full undistorted image) before cropping
    print(f"Drawing a grid with {100}px spacing...")
    draw_grid(dst, line_spacing=100, color=(0, 0, 255), thickness=2)
    # --- END OF NEW CODE ---

    # Crop the image (which now has a grid)
    x, y, w_crop, h_crop = roi
    dst_cropped = dst[y:y+h_crop, x:x+w_crop]

    # Resize for display if they are very large
    max_display_height = 800
    if h > max_display_height:
        scale = max_display_height / h
        img_display = cv.resize(img, None, fx=scale, fy=scale)
        dst_cropped_display = cv.resize(dst_cropped, None, fx=scale, fy=scale)
    else:
        img_display = img.copy() # Make a copy to avoid drawing on original 'img'
        dst_cropped_display = dst_cropped

    # --- NEW: DRAW GRID ON ORIGINAL IMAGE (USER REQUEST) ---
    print(f"Drawing a grid on the original image for comparison...")
    draw_grid(img_display, line_spacing=100, color=(0, 0, 255), thickness=2)
    # --- END OF NEW CODE ---

    # --- START OF FIX ---
    # Get the height of the (potentially resized) original image
    h_orig_display = img_display.shape[0]
    w_orig_display = img_display.shape[1]

    # Get the height of the (potentially resized) cropped image
    h_crop_display = dst_cropped_display.shape[0]
    w_crop_display = dst_cropped_display.shape[1]

    # If the heights don't match, resize the cropped image to match the original's height
    if h_orig_display != h_crop_display:
        print(f"Resizing preview: Cropped height {h_crop_display} does not match original height {h_orig_display}.")
        # Calculate new width to maintain aspect ratio
        new_w = int(w_crop_display * (h_orig_display / h_crop_display))
        # Resize the cropped image to match the original's height
        dst_cropped_display_resized = cv.resize(dst_cropped_display, (new_w, h_orig_display))
    else:
        # Heights match, no resize needed
        dst_cropped_display_resized = dst_cropped_display
    # --- END OF FIX ---

    # Stack the original image with the *resized* cropped image
    combined_image = np.hstack((img_display, dst_cropped_display_resized))
    
    cv.imshow('Original vs. Undistorted (Cropped & Gridded)', combined_image)
    
    print("\nDisplayed 'Original vs. Undistorted (Cropped & Gridded)' image.")
    print("Press any key to exit.")
    cv.waitKey(0)
    
    # Save the undistorted images for your report
    cv.imwrite("undistorted_test_image_with_grid.png", dst)
    cv.imwrite("undistorted_test_image_cropped_with_grid.png", dst_cropped)
    # --- NEW: SAVE ORIGINAL WITH GRID ---
    cv.imwrite("original_test_image_with_grid.png", img_display)
    print(f"Saved test undistorted images to 'undistorted_test_image_with_grid.png' and 'undistorted_test_image_cropped_with_grid.png'")
    print(f"Saved original test image with grid to 'original_test_image_with_grid.png'")
    # --- END OF NEW CODE ---

cv.destroyAllWindows()

print("\nScript finished.")