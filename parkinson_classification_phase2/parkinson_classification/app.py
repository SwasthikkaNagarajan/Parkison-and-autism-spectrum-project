from ultralytics import YOLO



# Load a pretrained classification model
model1 = YOLO('Parkinsonmodel.pt')

# Predict on an image
result = model1(r'test_images/np/3D_Brain_FLAIR_001.png',verbose=False)
# print(result)


myclasses = {1:'Parkinson',0:"Healthy"}
# clss_int = int(result[0].probs.top1conf.tolist())
classs_int = result[0].probs.top1

print(myclasses[classs_int])