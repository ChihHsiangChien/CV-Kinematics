import cv2
import numpy as np
import time
import cv2.aruco as aruco
import os

class LightTrailTracker:
    def __init__(self, scale=1.0):
        self.scale = scale
        self.M = None
        self.out_w, self.out_h = 0, 0
        self.canvas = None
        self.is_calibrated = False
        self.is_recording = False
        
        self.output_dir = "output_captures"
        if not os.path.exists(self.output_dir): os.makedirs(self.output_dir)
        
        # 背景參考
        self.bg_reference = None 
        self.bg_threshold = 30 

        # 預設：手動 1:1
        self.calib_mode = 1 
        self.target_ratio = (1.0, 1.0)
        self.target_ratio_label = "1:1"
        self.is_manual_active = True
        
        self.manual_points = []
        self.manual_step_labels = ["TOP-LEFT", "TOP-RIGHT", "BOTTOM-RIGHT", "BOTTOM-LEFT"]
        self.header_h = 80 
        
        self.zoom = 1.0
        self.offset_x, self.offset_y = 0, 0
        self.is_panning = False
        self.last_mouse_pos = (0, 0)
        self.source_display_scale = 1.0
        
        # 效能與反饋
        self.fps, self.frame_count = 0, 0
        self.start_time = time.time()
        self.save_feedback_time = 0
        self.bg_feedback_time = 0
        self.aruco_detected_count = 0
        self.last_aruco_data = None # 暫存偵測到的點

        # ArUco Setup
        self.aruco_dict = aruco.Dictionary_get(aruco.DICT_4X4_50)
        self.parameters = aruco.DetectorParameters_create()

        self.buttons = [
            {"rect": (10, 80, 85, 30), "label": "M 1:1", "id": "m_1_1", "ratio": (1, 1), "rlab": "1:1"},
            {"rect": (105, 80, 85, 30), "label": "M 3:4", "id": "m_3_4", "ratio": (3, 4), "rlab": "3:4"},
            {"rect": (10, 115, 85, 30), "label": "M 4:3", "id": "m_4_3", "ratio": (4, 3), "rlab": "4:3"},
            {"rect": (105, 115, 85, 30), "label": "ArUco Mode", "id": "btn_aruco_mode"},
            {"rect": (10, 150, 180, 30), "label": "RUN ARUCO CALIB", "id": "btn_do_aruco"},
            {"rect": (10, 190, 85, 30), "label": "Record", "id": "btn_record"},
            {"rect": (105, 190, 85, 30), "label": "Stop", "id": "btn_stop"},
            {"rect": (10, 225, 85, 30), "label": "Clear", "id": "btn_clear"},
            {"rect": (105, 225, 85, 30), "label": "Save", "id": "btn_save"},
            {"rect": (10, 260, 85, 30), "label": "Reset BG", "id": "btn_reset_bg"},
            {"rect": (105, 260, 85, 30), "label": "Recalib", "id": "btn_recalib"},
            {"rect": (10, 300, 180, 30), "label": "Exit Program", "id": "btn_exit"},
        ]

    def create_ui(self):
        cv2.namedWindow("Control Panel")
        cv2.resizeWindow("Control Panel", 200, 500)
        def nothing(x): pass
        cv2.createTrackbar("Diff Thresh", "Control Panel", self.bg_threshold, 100, nothing)
        cv2.createTrackbar("Target FPS", "Control Panel", 30, 60, nothing)

    def draw_ui(self):
        ui_img = np.ones((500, 200, 3), dtype=np.uint8) * 180
        for btn in self.buttons:
            x, y, w, h = btn["rect"]
            active = False
            if btn["id"] == "btn_record" and self.is_recording: active = True
            elif btn["id"] == "btn_stop" and not self.is_recording: active = True
            elif btn["id"].startswith("m_") and self.is_manual_active and self.target_ratio == btn.get("ratio"): active = True
            elif btn["id"] == "btn_aruco_mode" and not self.is_manual_active and self.calib_mode == 0: active = True
            
            color = (0, 0, 180) if btn["id"] == "btn_record" and active else (60, 60, 60)
            if active and btn["id"] != "btn_record": color = (0, 120, 0)
            
            # RUN ARUCO CALIB 按鈕只有在偵測到 4 個時亮起提醒
            if btn["id"] == "btn_do_aruco" and self.aruco_detected_count == 4: color = (0, 150, 150)

            cv2.rectangle(ui_img, (x, y), (x + w, y + h), color, -1)
            cv2.putText(ui_img, btn["label"], (x + 10, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
        status = "RECORDING" if self.is_recording else "PAUSED"
        cv2.putText(ui_img, f"FPS: {int(self.fps)}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1)
        cv2.putText(ui_img, status, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255) if self.is_recording else (0,0,0), 2)
        if time.time() - self.save_feedback_time < 2.0: cv2.putText(ui_img, "DUAL SAVED!", (10, 350), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 150, 0), 2)
        if time.time() - self.bg_feedback_time < 1.5: cv2.putText(ui_img, "BG SNAP!", (10, 380), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 0, 0), 2)
        cv2.imshow("Control Panel", ui_img)

    def mouse_callback(self, event, x, y, flags, param):
        if param == "ui" and event == cv2.EVENT_LBUTTONDOWN:
            for btn in self.buttons:
                bx, by, bw, bh = btn["rect"]
                if bx <= x <= bx + bw and by <= y <= by + bh: self.handle_button(btn["id"], btn)
        if param == "source":
            if event == cv2.EVENT_RBUTTONDOWN: self.is_panning = True; self.last_mouse_pos = (x, y)
            elif event == cv2.EVENT_RBUTTONUP: self.is_panning = False
            elif event == cv2.EVENT_MOUSEMOVE and self.is_panning:
                dx, dy = x - self.last_mouse_pos[0], y - self.last_mouse_pos[1]
                self.offset_x += dx / (self.source_display_scale * self.zoom)
                self.offset_y += dy / (self.source_display_scale * self.zoom)
                self.last_mouse_pos = (x, y)
            elif event == cv2.EVENT_LBUTTONDOWN and self.is_manual_active:
                wx, wy = x / self.source_display_scale, (y / self.source_display_scale) - self.header_h
                if wy >= 0:
                    rx, ry = int((wx / self.zoom) - self.offset_x), int((wy / self.zoom) - self.offset_y)
                    if 0 <= rx < self.current_frame.shape[1] and 0 <= ry < self.current_frame.shape[0]:
                        if len(self.manual_points) < 4:
                            self.manual_points.append((rx, ry))
                            if len(self.manual_points) == 4: self.process_calibration(self.current_frame)

    def handle_button(self, btn_id, btn_obj=None):
        if btn_id == "btn_record": self.is_recording = True
        elif btn_id == "btn_stop": self.is_recording = False
        elif btn_id == "btn_clear": 
            if self.canvas is not None: self.canvas.fill(0)
        elif btn_id == "btn_reset_bg":
            self.bg_reference = None; self.bg_feedback_time = time.time()
        elif btn_id == "btn_recalib":
            self.is_calibrated = False; self.M = None; self.manual_points = []; self.is_manual_active = True
            self.is_recording = False; self.zoom = 1.0; self.offset_x, self.offset_y = 0, 0; self.bg_reference = None
        elif btn_id == "btn_save":
            if self.canvas is not None and self.is_calibrated:
                ts = int(time.time())
                cv2.imwrite(os.path.join(self.output_dir, f"trail_fg_{ts}.png"), self.canvas)
                warped = cv2.warpPerspective(self.current_frame, self.M, (self.out_w, self.out_h))
                cv2.imwrite(os.path.join(self.output_dir, f"trail_mix_{ts}.png"), cv2.addWeighted(warped, 0.5, self.canvas, 1.0, 0))
                self.save_feedback_time = time.time()
        elif btn_id.startswith("m_"):
            self.is_manual_active = True; self.calib_mode = 1; self.is_calibrated = False; self.manual_points = []
            self.target_ratio = btn_obj["ratio"]; self.target_ratio_label = btn_obj["rlab"]; self.bg_reference = None
        elif btn_id == "btn_aruco_mode":
            self.calib_mode = 0; self.is_calibrated = False; self.is_manual_active = False; self.bg_reference = None
        elif btn_id == "btn_do_aruco":
            if self.calib_mode == 0 and self.aruco_detected_count == 4 and self.last_aruco_data is not None:
                self.process_calibration(self.current_frame, self.last_aruco_data)
        elif btn_id == "btn_exit": self.keep_running = False

    def process_calibration(self, frame, aruco_pts=None):
        h, w = frame.shape[:2]
        rw, rh = self.target_ratio if aruco_pts is None else (297, 210)
        pts_src = np.array(self.manual_points if aruco_pts is None else aruco_pts, dtype=np.float32)
        base_w, base_h = rw * 400 / max(rw, rh), rh * 400 / max(rw, rh)
        pts_dst_basic = np.array([[0, 0], [base_w, 0], [base_w, base_h], [0, base_h]], dtype=np.float32)
        M_basic = cv2.getPerspectiveTransform(pts_src, pts_dst_basic)
        img_corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32).reshape(-1, 1, 2)
        transformed_corners = cv2.perspectiveTransform(img_corners, M_basic)
        min_x, max_x = np.min(transformed_corners[:, 0, 0]), np.max(transformed_corners[:, 0, 0])
        min_y, max_y = np.min(transformed_corners[:, 0, 1]), np.max(transformed_corners[:, 0, 1])
        T = np.array([[1, 0, -min_x], [0, 1, -min_y], [0, 0, 1]], dtype=np.float32)
        self.M = T @ M_basic
        self.out_w, self.out_h = int(max_x - min_x), int(max_y - min_y)
        self.canvas = np.zeros((self.out_h, self.out_w, 3), dtype=np.uint8)
        self.is_calibrated = True; self.is_manual_active = False

    def list_cameras(self):
        cams = []
        for i in range(5):
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                if cap.read()[0]: cams.append(i)
                cap.release()
        return cams

    def run(self):
        cams = self.list_cameras()
        if not cams: return
        print(f"Cameras: {cams}")
        source = int(input(f"Select Camera: ") or cams[0])
        cap = cv2.VideoCapture(source)
        
        self.create_ui()
        cv2.setMouseCallback("Control Panel", self.mouse_callback, param="ui")
        cv2.namedWindow("Source (Webcam)")
        cv2.setMouseCallback("Source (Webcam)", self.mouse_callback, param="source")

        self.keep_running = True
        while self.keep_running:
            ret, frame = cap.read()
            if not ret: break
            self.current_frame = frame.copy()
            
            # FPS & Params
            self.frame_count += 1
            if time.time() - self.start_time > 1.0:
                self.fps = self.frame_count / (time.time() - self.start_time)
                self.frame_count = 0; self.start_time = time.time()
            target_fps = max(1, cv2.getTrackbarPos("Target FPS", "Control Panel"))
            self.bg_threshold = cv2.getTrackbarPos("Diff Thresh", "Control Panel")

            # --- Source 顯示處理 ---
            img_h, img_w = frame.shape[:2]
            map_m = np.float32([[self.zoom, 0, self.offset_x * self.zoom], [0, self.zoom, self.offset_y * self.zoom]])
            view_frame = cv2.warpAffine(frame, map_m, (img_w, img_h), borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0))
            disp_full = cv2.copyMakeBorder(view_frame, self.header_h, 0, 0, 0, cv2.BORDER_CONSTANT, value=(30, 30, 30))
            
            if self.is_recording: cv2.circle(disp_full, (disp_full.shape[1]-30, 40), 10, (0,0,255), -1)
            if time.time() - self.save_feedback_time < 1.0:
                cv2.putText(disp_full, "DUAL SAVED!", (int(disp_full.shape[1]/2)-120, int(disp_full.shape[0]/2)), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

            # --- 校正邏輯 ---
            if not self.is_calibrated:
                if self.is_manual_active:
                    cv2.putText(disp_full, f"MANUAL {self.target_ratio_label} MODE", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    step = len(self.manual_points)
                    if step < 4: cv2.putText(disp_full, f">> STEP {step+1}: CLICK {self.manual_step_labels[step]}", (15, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                    for idx, (rx, ry) in enumerate(self.manual_points):
                        vx, vy = int((rx + self.offset_x) * self.zoom), int((ry + self.offset_y) * self.zoom) + self.header_h
                        if self.header_h <= vy < disp_full.shape[0]: cv2.circle(disp_full, (vx, vy), 8, (0, 255, 0), -1)
                elif self.calib_mode == 0:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    corners, ids, _ = aruco.detectMarkers(gray, self.aruco_dict, parameters=self.parameters)
                    
                    found_ids = []
                    if ids is not None:
                        found_ids = ids.flatten().tolist()
                        aruco.drawDetectedMarkers(view_frame, corners, ids)
                        disp_full = cv2.copyMakeBorder(view_frame, self.header_h, 0, 0, 0, cv2.BORDER_CONSTANT, value=(30, 30, 30))
                    
                    # 統計正確的 0,1,2,3 數量
                    target_set = {0, 1, 2, 3}
                    valid_found = [i for i in found_ids if i in target_set]
                    self.aruco_detected_count = len(set(valid_found))
                    
                    status_msg = f"ARUCO MODE | DETECTED: {self.aruco_detected_count}/4"
                    color = (0, 255, 0) if self.aruco_detected_count == 4 else (0, 255, 255)
                    cv2.putText(disp_full, status_msg, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                    
                    if self.aruco_detected_count < 4:
                        missing = target_set - set(valid_found)
                        cv2.putText(disp_full, f"MISSING IDs: {list(missing)}", (15, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                    else:
                        cv2.putText(disp_full, ">> ALL FOUND! CLICK [RUN ARUCO CALIB] TO START", (15, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                        # 暫存點位資訊以便按鈕觸發
                        m_map = {mid[0]: corners[i][0].mean(axis=0) for i, mid in enumerate(ids) if mid[0] < 4}
                        self.last_aruco_data = [m_map[0], m_map[1], m_map[2], m_map[3]]
                else:
                    self.aruco_detected_count = 0

            target_h = 540
            self.source_display_scale = target_h / disp_full.shape[0]
            cv2.imshow("Source (Webcam)", cv2.resize(disp_full, (int(disp_full.shape[1]*self.source_display_scale), target_h)))

            if self.is_calibrated and self.M is not None:
                warped = cv2.warpPerspective(frame, self.M, (self.out_w, self.out_h))
                if self.bg_reference is None: self.bg_reference = warped.copy()
                diff = cv2.absdiff(warped, self.bg_reference)
                _, fg_mask = cv2.threshold(cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY), self.bg_threshold, 255, cv2.THRESH_BINARY)
                fg_mask = cv2.dilate(cv2.erode(fg_mask, None, iterations=1), None, iterations=2)
                fg_obj = cv2.bitwise_and(warped, warped, mask=fg_mask)
                cv2.imshow("Foreground Mask", cv2.resize(fg_mask, (320, int(320 * self.out_h / self.out_w))))
                cv2.imshow("Foreground Object", cv2.resize(fg_obj, (320, int(320 * self.out_h / self.out_w))))
                if self.is_recording: self.canvas = cv2.max(self.canvas, fg_obj)
                res = cv2.addWeighted(warped, 0.5, self.canvas, 1.0, 0)
                rh = 540; rw = int(self.out_w * (rh / self.out_h))
                cv2.imshow("Result", cv2.resize(res, (rw, rh)))

            self.draw_ui()
            if cv2.waitKey(max(1, int(1000/target_fps))) & 0xFF == ord('q'): break

        cap.release(); cv2.destroyAllWindows()

if __name__ == "__main__":
    tracker = LightTrailTracker(); tracker.run()
