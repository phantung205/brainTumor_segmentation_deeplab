import os


def validate_image(image):
    image_name = image.filename

    if image_name == "":
        raise ValueError("lỗi chưa chọn ảnh")

    ext,name = os.path.splitext(image_name)

    ext = ext.lower()

    allowed = {".jpg", ".jpeg", ".png"}

    if ext not in allowed:
        return False, "Ảnh phải có định dạng jpg, jpeg hoặc png."

