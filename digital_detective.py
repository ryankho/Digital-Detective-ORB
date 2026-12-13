"""
Lab Activity: Digital Detective (Feature Extraction & Matching)
Locate a "clue" object inside a larger "scene" using ORB + Brute-Force matching.

Usage:
    python digital_detective.py --query images/clue.jpg --scene images/scene.jpg
Outputs (in --out, default ./output):
    keypoints_query.jpg, keypoints_scene.jpg   - detected ORB keypoints
    matches_all.jpg                            - all good matches (after ratio test)
    matches_inliers_box.jpg                    - RANSAC inliers + bounding box in scene
    results.json                               - numbers for the reflection
"""
import argparse
import json
import os

import cv2
import numpy as np


def load_and_preprocess(path, max_dim=1200):
    """Step 1: read colour image, resize if huge (phone photos), convert to grayscale."""
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    h, w = img.shape[:2]
    scale = max_dim / max(h, w)
    if scale < 1:  # downscale only; keeps ORB fast and the output image readable
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img, gray


def detect_and_describe(orb, gray):
    """Step 2: ORB keypoints (oriented FAST) + binary descriptors (rotated BRIEF)."""
    keypoints, descriptors = orb.detectAndCompute(gray, None)
    return keypoints, descriptors


def match_features(des_q, des_s, ratio=0.75):
    """Step 3: Brute-force Hamming matching + Lowe's ratio test."""
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    knn = bf.knnMatch(des_q, des_s, k=2)
    good = []
    for pair in knn:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < ratio * n.distance:  # best match clearly better than 2nd best
            good.append(m)
    good.sort(key=lambda m: m.distance)
    return knn, good


def locate_object(kp_q, kp_s, good, query_shape, min_matches=10):
    """Optional challenge: homography with RANSAC, then project the clue's corners."""
    if len(good) < min_matches:
        return None, None
    src = np.float32([kp_q[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kp_s[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    if H is None:
        return None, None
    h, w = query_shape[:2]
    corners = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]).reshape(-1, 1, 2)
    box = cv2.perspectiveTransform(corners, H)
    return box, mask.ravel().astype(bool)


def main():
    ap = argparse.ArgumentParser(description="Digital Detective - ORB feature matching")
    ap.add_argument("--query", required=True, help="close-up clue image")
    ap.add_argument("--scene", required=True, help="wider scene image")
    ap.add_argument("--out", default="output", help="output folder")
    ap.add_argument("--nfeatures", type=int, default=2000, help="max ORB keypoints per image")
    ap.add_argument("--ratio", type=float, default=0.75, help="Lowe's ratio threshold")
    ap.add_argument("--draw", type=int, default=50, help="how many matches to draw")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    # 1. Load & preprocess
    img_q, gray_q = load_and_preprocess(args.query)
    img_s, gray_s = load_and_preprocess(args.scene)

    # 2. Detect & describe
    orb = cv2.ORB_create(nfeatures=args.nfeatures)
    kp_q, des_q = detect_and_describe(orb, gray_q)
    kp_s, des_s = detect_and_describe(orb, gray_s)
    print(f"Keypoints  - query: {len(kp_q)}, scene: {len(kp_s)}")
    if des_q is None or des_s is None:
        raise SystemExit("No descriptors found - image is too blurry/plain.")

    cv2.imwrite(os.path.join(args.out, "keypoints_query.jpg"),
                cv2.drawKeypoints(img_q, kp_q, None, (0, 255, 0),
                                  cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS))
    cv2.imwrite(os.path.join(args.out, "keypoints_scene.jpg"),
                cv2.drawKeypoints(img_s, kp_s, None, (0, 255, 0),
                                  cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS))

    # 3. Match
    knn, good = match_features(des_q, des_s, args.ratio)
    print(f"Raw matches (k=1): {len(knn)}, after ratio test ({args.ratio}): {len(good)}")

    # 4. Visualise all good matches
    vis_all = cv2.drawMatches(img_q, kp_q, img_s, kp_s, good[:args.draw], None,
                              matchColor=(0, 255, 0),
                              flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    cv2.imwrite(os.path.join(args.out, "matches_all.jpg"), vis_all)

    # Optional challenge: homography + bounding box
    box, inlier_mask = locate_object(kp_q, kp_s, good, img_q.shape)
    n_inliers = int(inlier_mask.sum()) if inlier_mask is not None else 0
    scene_boxed = img_s.copy()
    if box is not None:
        cv2.polylines(scene_boxed, [np.int32(box)], True, (0, 0, 255), 4, cv2.LINE_AA)
        inliers = [m for m, ok in zip(good, inlier_mask) if ok]
        outliers = [m for m, ok in zip(good, inlier_mask) if not ok]
        vis = cv2.drawMatches(img_q, kp_q, scene_boxed, kp_s, inliers[:args.draw], None,
                              matchColor=(0, 255, 0),
                              flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
        # overlay outliers (false matches) in red so they are visible in the report
        vis = cv2.drawMatches(img_q, kp_q, scene_boxed, kp_s, outliers[:args.draw], vis,
                              matchColor=(0, 0, 255),
                              flags=cv2.DrawMatchesFlags_DRAW_OVER_OUTIMG
                              | cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
        cv2.imwrite(os.path.join(args.out, "matches_inliers_box.jpg"), vis)
        print(f"Homography inliers (RANSAC): {n_inliers}/{len(good)} "
              f"({100 * n_inliers / len(good):.1f}%) -> object located")
    else:
        print("Not enough good matches for a homography - object not located.")

    results = {
        "query_size": list(img_q.shape[:2]),
        "scene_size": list(img_s.shape[:2]),
        "keypoints_query": len(kp_q),
        "keypoints_scene": len(kp_s),
        "raw_matches": len(knn),
        "good_matches_ratio_test": len(good),
        "ransac_inliers": n_inliers,
        "ransac_outliers": len(good) - n_inliers,
        "inlier_ratio": round(n_inliers / len(good), 3) if good else 0,
        "mean_hamming_distance_good": round(float(np.mean([m.distance for m in good])), 2) if good else None,
        "object_located": box is not None,
        "bounding_box": np.int32(box).reshape(-1, 2).tolist() if box is not None else None,
    }
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
