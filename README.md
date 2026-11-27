Đề bài

Assignment 3: 
Sử dụng NumPy để tự xây dựng mô hình Soft-margin SVM.
Huấn luyện mô hình bằng thuật toán Stochastic Gradient Descent (SGD) trên bộ dữ liệu Chest X-Ray Images (Pneumonia).
Thay đổi kích thước ảnh về 512 × 512 pixel.
Đánh giá mô hình bằng Precision, Recall và F1-score.

Assignment 4: 
Xây dựng mô hình SVM bằng thư viện Machine Learning (Scikit-learn).
Huấn luyện trên cùng bộ dữ liệu, sử dụng ảnh kích thước 512 × 512 pixel.
Đánh giá bằng Precision, Recall và F1-score.
So sánh kết quả với mô hình SVM tự triển khai ở Assignment 3.

Hướng giải quyết:
- Đọc ảnh bằng OpenCV, chuyển ảnh về grayscale và resize về 512 x 512.
- Chuyển ảnh thành vector một chiều, chuẩn hóa pixel về khoảng [0, 1].
- Gán nhãn -1 cho ảnh bình thường và 1 cho ảnh viêm phổi.
- Xáo trộn tập train trước khi huấn luyện.
- Assignment 3: sử dụng hinge loss và SGD để cập nhật trọng số và bias của mô hình SVM tự xây dựng.
- Assignment 4: sử dụng SGDClassifier với loss="hinge" để huấn luyện mô hình SVM bằng thư viện Scikit-learn.
- Cả hai mô hình sử dụng cùng dữ liệu, 5 epochs và learning rate 0.00001 với C = 1 (alpha = 1 ở mô hình thư viện).
