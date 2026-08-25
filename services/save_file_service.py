import os
from datetime import datetime
from src import config


def save_image_upload(image):
    # Kiểm tra file
    if image is None:
        raise ValueError("Không tìm thấy file ảnh")

    # Tạo timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Lấy tên file
    original_name = image.filename

    # Lấy tên file không có extension
    name = os.path.splitext(original_name)[0]

    # Lấy extension
    extension = os.path.splitext(original_name)[1].lower()

    # Tên file lưu
    filename = f"{name}_{timestamp}{extension}"

    # Đường dẫn lưu
    input_path = os.path.join(
        config.dir_uploads,
        filename
    )

    # Đảm bảo thư mục tồn tại
    os.makedirs(config.dir_uploads, exist_ok=True)

    # Lưu file
    image.save(input_path)

    return input_path, timestamp, name


def save_image_result(image_result, timestamp, name):

    # Tên file kết quả
    output_name = f"{name}_predict_{timestamp}.png"

    # Đường dẫn lưu
    output_path = os.path.join(
        config.dir_results,
        output_name
    )

    # Đảm bảo thư mục tồn tại
    os.makedirs(config.dir_results, exist_ok=True)

    # Lưu ảnh PIL
    image_result.save(output_path)

    return output_name