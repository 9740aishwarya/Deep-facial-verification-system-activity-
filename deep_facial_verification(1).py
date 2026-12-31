"""
Deep Facial Verification System
--------------------------------
Install:
    pip install deepface opencv-python matplotlib tf-keras

Run:
    python deep_facial_verification.py --img1 person1.jpg --img2 person2.jpg

The script compares two face images using a pretrained DeepFace model,
prints the result, and saves verification_output.png.
Use images only with the subjects' informed consent.
"""

import argparse
import cv2
from deepface import DeepFace
from PIL import Image, ImageDraw, ImageFont

def load_font(size, bold=False):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold
        else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default()

def create_output_image(img1_path, img2_path, result, output_path):
    # Load and resize the two input images for the result report.
    def prepare(path):
        image = Image.open(path).convert("RGB")
        image.thumbnail((300, 300))
        canvas = Image.new("RGB", (320, 320), "white")
        x = (320 - image.width) // 2
        y = (320 - image.height) // 2
        canvas.paste(image, (x, y))
        return canvas

    first = prepare(img1_path)
    second = prepare(img2_path)

    verified = bool(result.get("verified", False))
    distance = result.get("distance", None)
    threshold = result.get("threshold", None)
    status = "MATCH" if verified else "NOT MATCH"
    status_color = (20, 130, 70) if verified else (190, 45, 45)

    report = Image.new("RGB", (760, 560), (245, 247, 250))
    draw = ImageDraw.Draw(report)
    title_font = load_font(28, True)
    heading_font = load_font(19, True)
    body_font = load_font(17)
    result_font = load_font(32, True)

    draw.text((30, 20), "DEEP FACIAL VERIFICATION SYSTEM", fill=(25, 48, 85), font=title_font)
    draw.text((30, 75), "Input face images", fill=(45, 55, 70), font=heading_font)
    report.paste(first, (40, 115))
    report.paste(second, (400, 115))
    draw.text((120, 445), "Image 1", fill=(45, 55, 70), font=body_font)
    draw.text((480, 445), "Image 2", fill=(45, 55, 70), font=body_font)

    draw.line((30, 480, 730, 480), fill=(190, 198, 208), width=2)
    draw.text((35, 495), "Verification:", fill=(45, 55, 70), font=heading_font)
    draw.text((220, 488), status, fill=status_color, font=result_font)

    details = []
    if distance is not None:
        details.append(f"Distance: {float(distance):.4f}")
    if threshold is not None:
        details.append(f"Threshold: {float(threshold):.4f}")
    if details:
        draw.text((35, 535), " | ".join(details), fill=(65, 75, 90), font=body_font)

    report.save(output_path)
    print(f"Output image saved to: {output_path}")

def main():
    parser = argparse.ArgumentParser(description="Compare two face images.")
    parser.add_argument("--img1", required=True, help="Path to first face image")
    parser.add_argument("--img2", required=True, help="Path to second face image")
    parser.add_argument("--model", default="Facenet512",
                        help="DeepFace model (default: Facenet512)")
    parser.add_argument("--detector", default="opencv",
                        help="Face detector backend (default: opencv)")
    parser.add_argument("--output", default="verification_output.png",
                        help="Output report image filename")
    args = parser.parse_args()

    for image_path in (args.img1, args.img2):
        if not os.path.isfile(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")

    # Enforce face detection and compare the two face embeddings.
    result = DeepFace.verify(
        img1_path=args.img1,
        img2_path=args.img2,
        model_name=args.model,
        detector_backend=args.detector,
        distance_metric="cosine",
        enforce_detection=True
    )

    verified = result.get("verified", False)
    print("\\nDEEP FACIAL VERIFICATION RESULT")
    print("--------------------------------")
    print("Status:", "MATCH" if verified else "NOT MATCH")
    print("Distance:", result.get("distance"))
    print("Threshold:", result.get("threshold"))
    print("Model:", args.model)

    create_output_image(args.img1, args.img2, result, args.output)

if __name__ == "__main__":
    main()
