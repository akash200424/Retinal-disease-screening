import tensorflow as tf

IMG_SIZE = (224, 224)
BATCH_SIZE = 16

train_dataset = tf.keras.preprocessing.image_dataset_from_directory(
    "dataset/train",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)



print("Classes:", train_dataset.class_names)
rejected = 0


# Now normalize
train_dataset = train_dataset.map(lambda x, y: (x/255.0, y))
