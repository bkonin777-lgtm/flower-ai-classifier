import tensorflow as tf
from tensorflow.keras.applications import VGG16
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout

print("1. Downloading and preparing the Flowers dataset...")
dataset_url = "https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz"
data_dir = tf.keras.utils.get_file('flower_photos', origin=dataset_url, untar=True)

# Split into Training (80%) and Validation (20%)
train_dataset = tf.keras.utils.image_dataset_from_directory(
    data_dir, validation_split=0.2, subset="training", seed=123,
    image_size=(150, 150), batch_size=32
)
val_dataset = tf.keras.utils.image_dataset_from_directory(
    data_dir, validation_split=0.2, subset="validation", seed=123,
    image_size=(150, 150), batch_size=32
)

print("2. Loading pre-trained VGG16 model...")
base_model = VGG16(weights='imagenet', include_top=False, input_shape=(150, 150, 3))
base_model.trainable = False # Freeze VGG16 layers

print("3. Building your custom classification layers...")
model = Sequential([
    base_model,
    GlobalAveragePooling2D(),
    Dense(128, activation='relu'),
    Dropout(0.2),
    Dense(5, activation='softmax') # 5 flower types
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

print("4. Training the model (this will take a couple of minutes)...")
model.fit(train_dataset, validation_data=val_dataset, epochs=3)

print("5. Saving the trained model brain...")
model.save('my_flower_model.h5')
print("Finished! 'my_flower_model.h5' is ready.")