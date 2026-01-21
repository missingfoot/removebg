"""
Background Removal App using Gradio and rembg with BiRefNet model.
Run: python app.py
"""

import gradio as gr
from rembg import remove, new_session
from PIL import Image
import io


# Load BiRefNet session once at startup for better performance
print("Loading BiRefNet model (this may take a moment on first run)...")
SESSION = new_session("birefnet-general")
print("Model loaded!")


def remove_background(input_image):
    """Remove background from the input image using BiRefNet."""
    if input_image is None:
        return None

    # Convert to PIL Image if needed
    if not isinstance(input_image, Image.Image):
        input_image = Image.fromarray(input_image)

    # Remove background using pre-loaded session
    output_image = remove(input_image, session=SESSION)

    return output_image


# Build the Gradio interface
with gr.Blocks(
    theme=gr.themes.Soft(
        primary_hue="blue",
        neutral_hue="slate",
    ).set(
        body_background_fill="*neutral_950",
        body_background_fill_dark="*neutral_950",
        block_background_fill="*neutral_900",
        block_background_fill_dark="*neutral_900",
        border_color_primary="*neutral_700",
        border_color_primary_dark="*neutral_700",
    ),
    title="Background Remover",
    css="""
        .gradio-container { max-width: 1200px !important; }
        footer { display: none !important; }
    """
) as demo:

    gr.Markdown(
        """
        # Background Remover
        Upload an image to remove its background using the BiRefNet model.
        """,
        elem_classes="text-center"
    )

    with gr.Row():
        with gr.Column():
            input_image = gr.Image(
                label="Upload Image",
                type="pil",
                sources=["upload", "clipboard"],
                height=400,
            )
            process_btn = gr.Button("Remove Background", variant="primary", size="lg")

        with gr.Column():
            output_image = gr.Image(
                label="Result (PNG with transparency)",
                type="pil",
                format="png",
                height=400,
            )
            download_btn = gr.DownloadButton(
                "Download PNG",
                visible=False,
                variant="secondary",
                size="lg",
            )

    # State to hold the output image for download
    output_state = gr.State()

    def process_and_prepare_download(img):
        """Process image and prepare download file."""
        if img is None:
            return None, None, gr.update(visible=False)

        result = remove_background(img)

        # Save to bytes for download
        img_bytes = io.BytesIO()
        result.save(img_bytes, format="PNG")
        img_bytes.seek(0)

        # Save to temp file for download button
        temp_path = "/tmp/removed_bg.png"
        result.save(temp_path, format="PNG")

        return result, temp_path, gr.update(visible=True, value=temp_path)

    process_btn.click(
        fn=process_and_prepare_download,
        inputs=[input_image],
        outputs=[output_image, output_state, download_btn],
    )

    # Also process on image upload for convenience
    input_image.change(
        fn=process_and_prepare_download,
        inputs=[input_image],
        outputs=[output_image, output_state, download_btn],
    )


if __name__ == "__main__":
    demo.launch(inbrowser=True)
