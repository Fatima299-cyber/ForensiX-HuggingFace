# ============================================================================
# IMAGE FORGERY DETECTION SYSTEM - CORE IMPLEMENTATION
# Models: CNN (classification) + U-Net (localization)
# ============================================================================

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
import cv2
from PIL import Image
import matplotlib.pyplot as plt
from pathlib import Path
import os

# ============================================================================
# 1. ELA (Error Level Analysis) PREPROCESSING
# ============================================================================
class ELAPreprocessor:
    """Handles Error Level Analysis preprocessing for forgery detection"""

    def __init__(self, quality=90, output_size=(256, 256)):
        self.quality = quality
        self.output_size = output_size

    def compute_ela(self, image_path):
        """Compute ELA for a given image"""
        original = Image.open(image_path).convert('RGB')

        temp_path = 'temp_compressed.jpg'
        original.save(temp_path, 'JPEG', quality=self.quality)

        compressed = Image.open(temp_path)

        ela_image = np.array(original).astype(float) - np.array(compressed).astype(float)

        ela_map = np.mean(np.abs(ela_image), axis=2)
        ela_map = (ela_map - ela_map.min()) / (ela_map.max() - ela_map.min() + 1e-8)

        ela_map = cv2.resize(ela_map, self.output_size)

        # Clean up temp file
        if os.path.exists(temp_path):
            os.remove(temp_path)

        return ela_map

    def preprocess_image(self, image_path):
        """Complete preprocessing pipeline"""
        ela_map = self.compute_ela(image_path)

        original = cv2.imread(str(image_path))
        original = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
        original_resized = cv2.resize(original, self.output_size)

        ela_input = np.expand_dims(ela_map, axis=-1)

        return ela_input, original_resized, ela_map


# ============================================================================
# 2. CNN MODEL FOR FORGERY CLASSIFICATION (Is it forged? YES or NO)
# ============================================================================

class CNNForForgeryClassification:
    """
    CNN model for binary classification:
    Input  : ELA map (256x256x1)
    Output : Probability of forgery (0 = authentic, 1 = forged)
    """

    def __init__(self, input_shape=(256, 256, 1)):
        self.input_shape = input_shape
        self.model = self.build_cnn()

    def build_cnn(self):
        inputs = layers.Input(shape=self.input_shape, name='cnn_input')

        # Block 1
        x = layers.Conv2D(32, 3, padding='same', activation='relu')(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(32, 3, padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D(2)(x)
        x = layers.Dropout(0.25)(x)

        # Block 2
        x = layers.Conv2D(64, 3, padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(64, 3, padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D(2)(x)
        x = layers.Dropout(0.25)(x)

        # Block 3
        x = layers.Conv2D(128, 3, padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(128, 3, padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D(2)(x)
        x = layers.Dropout(0.25)(x)

        # Block 4
        x = layers.Conv2D(256, 3, padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D(2)(x)
        x = layers.Dropout(0.25)(x)

        # Classifier head
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dense(256, activation='relu')(x)
        x = layers.Dropout(0.5)(x)
        x = layers.Dense(128, activation='relu')(x)
        x = layers.Dropout(0.5)(x)
        outputs = layers.Dense(1, activation='sigmoid', name='cnn_output')(x)

        model = Model(inputs=inputs, outputs=outputs, name='CNN_ForgeryClassifier')
        return model

    def get_model(self):
        return self.model


# ============================================================================
# 3. U-NET MODEL FOR FORGERY LOCALIZATION (Where is the forgery?)
# ============================================================================

class UNetForForgeryDetection:
    """
    U-Net model for pixel-level forgery mask prediction:
    Input  : ELA map (256x256x1)
    Output : Forgery mask (256x256x1) — white = forged pixels
    """

    def __init__(self, input_shape=(256, 256, 1)):
        self.input_shape = input_shape
        self.model = self.build_unet()

    def conv_block(self, inputs, filters, dropout_rate=0.1):
        x = layers.Conv2D(filters, 3, padding='same', activation='relu')(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(dropout_rate)(x)
        x = layers.Conv2D(filters, 3, padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        return x

    def encoder_block(self, inputs, filters, dropout_rate=0.1):
        x = self.conv_block(inputs, filters, dropout_rate)
        p = layers.MaxPooling2D(pool_size=(2, 2))(x)
        return x, p

    def decoder_block(self, inputs, skip_connection, filters, dropout_rate=0.1):
        x = layers.Conv2DTranspose(filters, 2, strides=2, padding='same')(inputs)
        x = layers.Concatenate()([x, skip_connection])
        x = self.conv_block(x, filters, dropout_rate)
        return x

    def build_unet(self):
        inputs = layers.Input(shape=self.input_shape, name='unet_input')

        s1, p1 = self.encoder_block(inputs, 64)
        s2, p2 = self.encoder_block(p1, 128)
        s3, p3 = self.encoder_block(p2, 256)
        s4, p4 = self.encoder_block(p3, 512)

        b = self.conv_block(p4, 1024)

        d1 = self.decoder_block(b,  s4, 512)
        d2 = self.decoder_block(d1, s3, 256)
        d3 = self.decoder_block(d2, s2, 128)
        d4 = self.decoder_block(d3, s1, 64)

        outputs = layers.Conv2D(1, 1, activation='sigmoid', padding='same', name='unet_output')(d4)

        model = Model(inputs=inputs, outputs=outputs, name='UNet_ForgeryDetection')
        return model

    def get_model(self):
        return self.model


# ============================================================================
# 4. LOSS FUNCTIONS
# ============================================================================

def dice_coefficient(y_true, y_pred, smooth=1e-6):
    y_true_f = tf.keras.backend.flatten(y_true)
    y_pred_f = tf.keras.backend.flatten(y_pred)
    intersection = tf.keras.backend.sum(y_true_f * y_pred_f)
    return (2. * intersection + smooth) / (
        tf.keras.backend.sum(y_true_f) + tf.keras.backend.sum(y_pred_f) + smooth
    )

def dice_loss(y_true, y_pred):
    return 1 - dice_coefficient(y_true, y_pred)


# ============================================================================
# 5. TRAINERS
# ============================================================================

class CNNTrainer:
    """Handles CNN model training"""

    def __init__(self, model, learning_rate=1e-4):
        self.model = model
        self.learning_rate = learning_rate
        self.compile_model()

    def compile_model(self):
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss='binary_crossentropy',
            metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
        )

    def train(self, train_data, val_data, epochs=50, batch_size=16):
        X_train, y_train = train_data
        X_val, y_val = val_data

        callbacks = [
            keras.callbacks.ModelCheckpoint(
                'models/best_cnn_model.h5',
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                verbose=1,
                min_lr=1e-7
            ),
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=15,
                restore_best_weights=True,
                verbose=1
            )
        ]

        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )

        return history


class ForgeryDetectionTrainer:
    """Handles U-Net model training"""

    def __init__(self, model, learning_rate=1e-4):
        self.model = model
        self.learning_rate = learning_rate
        self.compile_model()

    def compile_model(self):
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss=dice_loss,
            metrics=[dice_coefficient, 'accuracy']
        )

    def train(self, train_data, val_data, epochs=100, batch_size=16):
        X_train, y_train = train_data
        X_val, y_val = val_data

        callbacks = [
            keras.callbacks.ModelCheckpoint(
                'models/best_unet_model.h5',
                monitor='val_loss',
                save_best_only=True,
                verbose=1
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                verbose=1,
                min_lr=1e-7
            ),
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=15,
                restore_best_weights=True,
                verbose=1
            )
        ]

        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )

        return history


# ============================================================================
# 6. VISUALIZATION
# ============================================================================

class ForgeryVisualizer:
    """Handles visualization of results"""

    @staticmethod
    def visualize_results(original_image, ela_map, predicted_mask, threshold=0.01):
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        axes[0, 0].imshow(original_image)
        axes[0, 0].set_title('Original Image', fontsize=14, fontweight='bold')
        axes[0, 0].axis('off')

        axes[0, 1].imshow(ela_map, cmap='jet')
        axes[0, 1].set_title('ELA Map', fontsize=14, fontweight='bold')
        axes[0, 1].axis('off')

        binary_mask = (predicted_mask > threshold).astype(np.uint8)
        axes[1, 0].imshow(binary_mask.squeeze(), cmap='Reds')
        axes[1, 0].set_title('U-Net Forgery Mask', fontsize=14, fontweight='bold')
        axes[1, 0].axis('off')

        overlay = original_image.copy().astype(float)
        mask_resized = cv2.resize(binary_mask.squeeze(),
                                  (original_image.shape[1], original_image.shape[0]))
        overlay[:, :, 0] = np.where(mask_resized > 0, 255, overlay[:, :, 0])
        overlay[:, :, 1] = np.where(mask_resized > 0, overlay[:, :, 1] * 0.3, overlay[:, :, 1])
        overlay[:, :, 2] = np.where(mask_resized > 0, overlay[:, :, 2] * 0.3, overlay[:, :, 2])
        axes[1, 1].imshow(overlay.astype(np.uint8))
        axes[1, 1].set_title('Forgery Overlay (Red = Tampered)', fontsize=14, fontweight='bold')
        axes[1, 1].axis('off')

        plt.tight_layout()
        os.makedirs('results', exist_ok=True)
        plt.savefig('results/forgery_result.png', dpi=150, bbox_inches='tight')
        plt.show()

        return fig

    @staticmethod
    def plot_training_history(cnn_history, unet_history):
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        axes[0, 0].plot(cnn_history.history['loss'], label='Train Loss', linewidth=2)
        axes[0, 0].plot(cnn_history.history['val_loss'], label='Val Loss', linewidth=2)
        axes[0, 0].set_title('CNN - Loss', fontweight='bold')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        axes[0, 1].plot(cnn_history.history['accuracy'], label='Train Acc', linewidth=2)
        axes[0, 1].plot(cnn_history.history['val_accuracy'], label='Val Acc', linewidth=2)
        axes[0, 1].set_title('CNN - Accuracy', fontweight='bold')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)

        axes[1, 0].plot(unet_history.history['loss'], label='Train Loss', linewidth=2)
        axes[1, 0].plot(unet_history.history['val_loss'], label='Val Loss', linewidth=2)
        axes[1, 0].set_title('U-Net - Dice Loss', fontweight='bold')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)

        axes[1, 1].plot(unet_history.history['dice_coefficient'], label='Train Dice', linewidth=2)
        axes[1, 1].plot(unet_history.history['val_dice_coefficient'], label='Val Dice', linewidth=2)
        axes[1, 1].set_title('U-Net - Dice Coefficient', fontweight='bold')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()
        os.makedirs('results', exist_ok=True)
        plt.savefig('results/training_history.png', dpi=150, bbox_inches='tight')
        plt.show()

        return fig


# ============================================================================
# 7. INFERENCE — uses BOTH CNN + U-Net together
# ============================================================================

def detect_forgery(image_path,
                   cnn_model_path='models/cnn_model.h5',
                   unet_model_path='models/unet_model.h5'):
    """
    Complete inference using both CNN and U-Net:
    - CNN  → decides IF the image is forged
    - U-Net → shows WHERE the forgery is
    """
    # 1. CNN - Load entire model (more robust to architecture changes)
    try:
        cnn_model = keras.models.load_model(cnn_model_path)
    except Exception as e:
        print(f"Warning: load_model failed for CNN, trying build+weights. Error: {e}")
        # Secondary fallback if someone modified the code to match
        cnn_builder = CNNForForgeryClassification()
        cnn_model = cnn_builder.get_model()
        cnn_model.load_weights(cnn_model_path)
    
    # 2. U-Net - Build and load_weights (hider for Conv2DTranspose version issues)
    unet_builder = UNetForForgeryDetection()
    unet_model = unet_builder.get_model()
    unet_model.load_weights(unet_model_path)

    ela_processor = ELAPreprocessor()
    # Base preprocessing at 256x256 (for U-Net)
    ela_input_unet, original_image, ela_map = ela_processor.preprocess_image(image_path)
    ela_batch_unet = np.expand_dims(ela_input_unet, axis=0)

    # Resize ELA map for CNN (which expects 128x128)
    ela_map_cnn = cv2.resize(ela_map, (128, 128))
    ela_input_cnn = np.expand_dims(np.expand_dims(ela_map_cnn, axis=-1), axis=0)

    cnn_confidence  = float(cnn_model.predict(ela_input_cnn, verbose=0)[0][0])
    predicted_mask  = unet_model.predict(ela_batch_unet, verbose=0)[0]
    is_forged       = cnn_confidence > 0.7

    print(f"CNN Confidence : {cnn_confidence:.2%}")
    print(f"Is Forged      : {is_forged}")

    visualizer = ForgeryVisualizer()
    fig = visualizer.visualize_results(original_image, ela_map, predicted_mask)

    return {
        'is_forged':      is_forged,
        'cnn_confidence': cnn_confidence,
        'predicted_mask': predicted_mask,
        'fig':            fig
    }


# ============================================================================
# 8. MAIN
# ============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("IMAGE FORGERY DETECTION — CNN + U-Net")
    print("=" * 60)
    print("\nBuilding CNN...")
    cnn = CNNForForgeryClassification(input_shape=(256, 256, 1))
    cnn.get_model().summary()
    print("\nBuilding U-Net...")
    unet = UNetForForgeryDetection(input_shape=(256, 256, 1))
    unet.get_model().summary()
    print("\nBoth models ready for training!")
