import tensorflow as tf
import numpy as np
import cv2
from tensorflow.keras.models import Model

def make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=None):
    """
    Generate GradCAM heatmap for a given image and model
    
    Args:
        img_array: Preprocessed image array (shape: 1, 224, 224, 3)
        model: Keras model
        last_conv_layer_name: Name of the last convolutional layer
        pred_index: Index of the class to visualize (None for top prediction)
    
    Returns:
        Heatmap array (normalized between 0 and 1)
    """
    try:
        # Create a model that maps the input image to the activations of the last conv layer
        # and the output predictions
        grad_model = Model(
            inputs=[model.inputs],
            outputs=[model.get_layer(last_conv_layer_name).output, model.output]
        )
        
        # Compute the gradient of the top predicted class for the input image
        # with respect to the activations of the last conv layer
        with tf.GradientTape() as tape:
            last_conv_layer_output, preds = grad_model(img_array)
            if pred_index is None:
                pred_index = tf.argmax(preds[0])
            class_channel = preds[:, pred_index]
        
        # This is the gradient of the output neuron with regard to the output feature map
        grads = tape.gradient(class_channel, last_conv_layer_output)
        
        # This is a vector where each entry is the mean intensity of the gradient
        # over a specific feature map channel
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        
        # Multiply each channel in the feature map array
        # by "how important this channel is" with regard to the top predicted class
        last_conv_layer_output = last_conv_layer_output[0]
        heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        
        # For visualization purposes, normalize the heatmap between 0 & 1
        heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
        
        return heatmap.numpy()
    
    except Exception as e:
        print(f"Error in make_gradcam_heatmap: {e}")
        raise

def create_gradcam_image(img, heatmap, alpha=0.4):
    """
    Overlay GradCAM heatmap on original image
    
    Args:
        img: Original image (PIL Image or numpy array) - should be 224x224
        heatmap: GradCAM heatmap from make_gradcam_heatmap
        alpha: Transparency of heatmap overlay (0.0 to 1.0)
    
    Returns:
        Superimposed image as numpy array (224, 224, 3)
    """
    try:
        # Convert PIL to numpy if needed
        if hasattr(img, 'mode'):
            img = np.array(img)
        
        # Ensure image is the right shape
        if len(img.shape) == 2:
            # Grayscale to RGB
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        elif img.shape[2] == 4:
            # RGBA to RGB
            img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
        
        # Ensure img is uint8
        if img.dtype != np.uint8:
            img = np.uint8(np.clip(img, 0, 1) * 255)
        
        # Resize heatmap to match image size
        heatmap_resized = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
        
        # Convert heatmap to RGB using JET colormap
        heatmap_uint8 = np.uint8(255 * heatmap_resized)
        heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        
        # Superimpose the heatmap on original image
        superimposed_img = cv2.addWeighted(img, 1 - alpha, heatmap_colored, alpha, 0)
        
        return superimposed_img
    
    except Exception as e:
        print(f"Error in create_gradcam_image: {e}")
        # Return original image if GradCAM fails
        if hasattr(img, 'mode'):
            return np.array(img)
        return img

def get_last_conv_layer_name(model):
    """
    Automatically find the last convolutional layer in the model
    
    Args:
        model: Keras model
    
    Returns:
        Name of last convolutional layer or None if not found
    """
    try:
        # Search from the end of the model backwards
        for layer in reversed(model.layers):
            # Check if it's a convolutional layer
            if 'conv' in layer.name.lower() and len(layer.output_shape) == 4:
                print(f"Found last conv layer: {layer.name}")
                return layer.name
        
        print("Warning: No convolutional layer found in model")
        return None
    
    except Exception as e:
        print(f"Error finding conv layer: {e}")
        return None

def list_conv_layers(model):
    """
    Utility function to list all convolutional layers in a model
    Useful for debugging
    
    Args:
        model: Keras model
    
    Returns:
        List of convolutional layer names
    """
    conv_layers = []
    for layer in model.layers:
        if 'conv' in layer.name.lower():
            conv_layers.append(layer.name)
    return conv_layers