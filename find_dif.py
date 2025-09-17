import cv2 # 圖片處理
#import numpy as np

# 讀取兩張圖片
image1 = cv2.imread('input_image/image1_1.jpg')
image2 = cv2.imread('input_image/image1_2.jpg')

# 取得圖片長寬
height, width, channels = image1.shape

# 圖片轉為灰階，更容易比較
gray1 = cv2.cvtColor(image1, cv2.COLOR_BGR2GRAY)
gray2 = cv2.cvtColor(image2, cv2.COLOR_BGR2GRAY)
# 輸出灰階圖片
cv2.imshow("Gray1", gray1)
cv2.imshow("Gray2", gray2)
#cv2.imwrite("output_image/gray1.jpg", gray2)

# 計算兩張圖片之間的差異
diff = cv2.absdiff(gray1, gray2)

# 差異圖轉換為二值化
_, thresh = cv2.threshold(diff, 50, 255, cv2.THRESH_BINARY)

# 找到差異處的輪廓
contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# 計算不同處
count = 0

# 在原圖上標註輪廓
for contour in contours:
    if cv2.contourArea(contour) > 13: # 設定輪廓的最小值
        x, y, w, h = cv2.boundingRect(contour) # 獲取輪廓矩形，並計算寬度和高度
        cv2.rectangle(image1, (x, y), (x+w, y+h), (0, 0, 255), 2) # 用紅色矩形框標註
        count = count + 1 # 不同處加一

# 顯示結果並儲存
cv2.imshow("Differences", image1)
cv2.imwrite("output_image/result1.jpg", image1)

# 在右下角添加文字，顯示不同處的數量
font_color = (0, 0, 0) #顏色
font = cv2.FONT_HERSHEY_SIMPLEX #字體
text = f"Differences: {count}" #內容

# 設置文字位置
text_x = 10 # image1.shape[1] - text_size[0] - 10
text_y = int(23 + (width / 85)) # image1.shape[0] - 10
cv2.putText(image1, text, (text_x, text_y), font, width/706, font_color, 2)

# 顯示結果並儲存最終結果
cv2.imshow("Differences_text", image1)
cv2.imshow("Image", image2)
cv2.imwrite("output_image_text/result1_text.jpg", image1)

cv2.waitKey(0) # 等待按鍵輸入
cv2.destroyAllWindows() # 關閉視窗
