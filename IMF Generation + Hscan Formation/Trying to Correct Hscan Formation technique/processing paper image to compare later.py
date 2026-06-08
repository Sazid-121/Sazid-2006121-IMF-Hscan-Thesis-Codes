import os
import cv2
import numpy as np

# -----------------------------
# Input and output folders
# -----------------------------
input_dir = r"D:\Thesis 2\My Hscan Code\0 000 Hscan aligned with the diagnostic paper\code in python\Paper photos to compare\benign\not_processed"
output_dir = r"D:\Thesis 2\My Hscan Code\0 000 Hscan aligned with the diagnostic paper\code in python\Paper photos to compare\benign"


os.makedirs(output_dir, exist_ok=True)

out_size = 299
valid_ext = [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"]

for filename in os.listdir(input_dir):

    ext = os.path.splitext(filename)[1].lower()
    if ext not in valid_ext:
        continue

    img_path = os.path.join(input_dir, filename)
    img = cv2.imread(img_path)

    if img is None:
        print("Could not read:", filename)
        continue

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    H = hsv[:, :, 0]
    S = hsv[:, :, 1]
    V = hsv[:, :, 2]

    # Detect colored H-scan ROI only
    # Removes both black and white border
    mask = (S > 60) & (V > 40)

    ys, xs = np.where(mask)

    if len(xs) == 0 or len(ys) == 0:
        print("No colored ROI found:", filename)
        continue

    x1 = xs.min()
    x2 = xs.max()
    y1 = ys.min()
    y2 = ys.max()

    cropped = img[y1:y2+1, x1:x2+1]

    resized = cv2.resize(cropped, (out_size, out_size), interpolation=cv2.INTER_LINEAR)

    save_path = os.path.join(output_dir, filename)
    cv2.imwrite(save_path, resized)

    print("Saved:", save_path)

print("Done.")