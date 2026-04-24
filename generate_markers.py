import cv2
import cv2.aruco as aruco
import numpy as np
import argparse

def generate_aruco_markers_clean(ids=[0, 1, 2, 3], size_mm=25, dpi=300):
    """
    產生乾淨的 ArUco 標記，僅在旁邊附帶極小的數字 ID。
    """
    # 換算標記像素大小
    marker_pixel_size = int((size_mm / 25.4) * dpi)
    # 設定旁邊留白的寬度 (只需一點點空間放數字)
    margin_pixel = int(marker_pixel_size * 0.2)
    
    total_width = marker_pixel_size + margin_pixel
    total_height = marker_pixel_size
    
    aruco_dict = aruco.Dictionary_get(aruco.DICT_4X4_50)
    
    print(f"產生標記中... 尺寸: {size_mm}mm, DPI: {dpi}")

    for marker_id in ids:
        # 建立白色畫布
        canvas = np.ones((total_height, total_width, 3), dtype=np.uint8) * 255
        
        # 產生標記
        marker_img = aruco.drawMarker(aruco_dict, marker_id, marker_pixel_size)
        marker_img_bgr = cv2.cvtColor(marker_img, cv2.COLOR_GRAY2BGR)
        
        # 將標記貼在右側
        canvas[0:marker_pixel_size, margin_pixel:total_width] = marker_img_bgr
        
        # 在左側邊緣放上小小的數字
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = marker_pixel_size / 400  # 非常小的字體
        thickness = 1
        text = str(marker_id)
        
        # 取得文字大小並靠底部放置
        text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
        text_x = (margin_pixel - text_size[0]) // 2
        text_y = total_height - 5 # 距離底部 5 像素
        
        cv2.putText(canvas, text, (max(0, text_x), text_y), font, font_scale, (100, 100, 100), thickness, cv2.LINE_AA)
        
        file_name = f"marker_{marker_id}.png"
        cv2.imwrite(file_name, canvas)
        print(f"已儲存: {file_name}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ids", type=int, nargs='+', default=[0, 1, 2, 3])
    parser.add_argument("--size", type=int, default=25)
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()
    generate_aruco_markers_clean(ids=args.ids, size_mm=args.size, dpi=args.dpi)
