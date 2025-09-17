import cv2 # 圖片處理
#import numpy as np

# 讀取兩張圖片
image1 = cv2.imread('input_image/image1_1.jpg')
image2 = cv2.imread('input_image/image1_2.jpg')

# 取得圖片長寬
height, width, channels = image1.shape

# 將圖片轉換為 HSV 顏色空間
hsv1 = cv2.cvtColor(image1, cv2.COLOR_BGR2HSV)
hsv2 = cv2.cvtColor(image2, cv2.COLOR_BGR2HSV)

# 計算兩張圖片的顏色直方圖
hist1 = cv2.calcHist([hsv1], [0, 1, 2], None, [256, 256, 256], [0, 256, 0, 256, 0, 256])
hist2 = cv2.calcHist([hsv2], [0, 1, 2], None, [256, 256, 256], [0, 256, 0, 256, 0, 256])

# 正規化直方圖
cv2.normalize(hist1, hist1, 0, 1, cv2.NORM_MINMAX)
cv2.normalize(hist2, hist2, 0, 1, cv2.NORM_MINMAX)

# 計算直方圖相似性，使用相關係數
similarity = cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL)
print(f"圖片相似度: {similarity}") # 輸出圖片相似度

# 計算兩張圖片之間的差異
diff = cv2.absdiff(hsv1, hsv2)

# 差異圖轉換為灰階
gray_diff = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)

# 差異圖轉換為二值化
_, thresh = cv2.threshold(gray_diff, 50, 255, cv2.THRESH_BINARY)

# 找到差異處的輪廓
contours, _ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# 計算不同處
count = 0

# 在原圖上畫出差異區域的輪廓
for contour in contours:
    if cv2.contourArea(contour) > 13: # 設定輪廓的最小值
        (x, y, w, h) = cv2.boundingRect(contour) # 獲取輪廓矩形，並計算寬度和高度
        cv2.rectangle(image1, (x, y), (x + w, y + h), (0, 0, 255), 2)  # 用紅色矩形框標註
        count = count + 1  # 不同處加一

# 顯示結果並儲存
cv2.imshow('Differences', image1)
cv2.imwrite('output_image_hsv/result1.jpg', image1)

# 在右下角添加文字，顯示不同處的數量
text = f'Differences: {count}' #內容
font = cv2.FONT_HERSHEY_SIMPLEX #字體

# 設置文字位置
text_x = 10
text_y = int(23 + (width / 85))
cv2.putText(image1, text, (text_x, text_y), font, width/706, (0, 0, 0), 2)

# 顯示結果並儲存
cv2.imshow('Differences_text', image1)
cv2.imshow("Image", image2)
cv2.imwrite('output_image_text_hsv/result1_text.jpg', image1)

cv2.waitKey(0) # 等待按鍵
cv2.destroyAllWindows() # 關閉視窗
