import torch
from PIL import Image
from diffusers import StableDiffusionImg2ImgPipeline
from transformers import BlipProcessor, BlipForConditionalGeneration
import os

IMAGE_PATH = "landscape.png"

SEASON_STYLES = {
    "winter": (
        "heavy snow covering the ground, bare frost covered trees, "
        "cold pale grey overcast sky, snow falling gently, frozen surfaces, "
        "icy atmosphere, everything blanketed in white snow"
    ),
    "autumn": (
        "golden and red autumn leaves on trees, orange foliage, "
        "warm golden sunset light, fallen leaves covering ground, "
        "rich warm amber and red tones everywhere"
    ),
    "spring": (
        "cherry blossom trees blooming, bright fresh green grass, "
        "soft warm sunlight, pink and white flowers everywhere, "
        "clear bright blue sky, fresh and vibrant atmosphere"
    ),
    "summer": (
        "lush vivid green trees and grass, bright sunny blue sky, "
        "white fluffy clouds, warm golden sunlight, "
        "vibrant saturated colors, hot sunny atmosphere"
    ),
}

NEGATIVE_PROMPT = (
    "watermark, shutterstock, logo, text, blurry, low quality, "
    "distorted, ugly, deformed, noisy, grainy, realistic photo, "
    "3d render, bad anatomy"
)


def load_captioner():
    print("Loading image recognition model (BLIP)...")
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    model = BlipForConditionalGeneration.from_pretrained(
        "Salesforce/blip-image-captioning-base"
    )
    print("Image recognition model ready!\n")
    return processor, model


def load_diffusion():
    print("Loading Stable Diffusion anime model...")
    print("First time downloads ~4GB. Please wait...\n")
    pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
        "nitrosocke/Ghibli-Diffusion",
        torch_dtype=torch.float32,
        safety_checker=None,
    )
    pipe = pipe.to("cpu")
    pipe.enable_attention_slicing()
    print("Stable Diffusion model ready!\n")
    return pipe


def recognize_image(image, processor, model):
    print("Analyzing your image...")
    inputs = processor(image, return_tensors="pt")
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=60)
    caption = processor.decode(output[0], skip_special_tokens=True)
    print(f"Image recognized as: {caption}\n")
    return caption


def detect_art_style(image):
    """Detect if image is anime/illustrated or realistic photo"""
    img_array = list(image.getdata())
    total_pixels = len(img_array)

    # Anime images tend to have large flat color regions
    # Check color variance — low variance = flat colors = anime style
    sample = img_array[::100]
    r_vals = [p[0] for p in sample]
    g_vals = [p[1] for p in sample]
    b_vals = [p[2] for p in sample]

    r_var = sum((x - sum(r_vals)/len(r_vals))**2 for x in r_vals) / len(r_vals)
    g_var = sum((x - sum(g_vals)/len(g_vals))**2 for x in g_vals) / len(g_vals)
    avg_variance = (r_var + g_var) / 2

    if avg_variance < 2500:
        return "anime"
    else:
        return "realistic"


def build_prompt(caption, season, art_style):
    season_description = SEASON_STYLES[season]

    if art_style == "anime":
        style_prefix = "anime style, Studio Ghibli, highly detailed anime landscape, masterpiece,"
    else:
        style_prefix = "photorealistic, highly detailed, professional photography, masterpiece,"

    prompt = (
        f"{style_prefix} {caption}, "
        f"transformed into {season} season, {season_description}, "
        f"same composition and scene, same objects and elements"
    )

    print(f"Art style detected: {art_style}")
    print(f"Generated prompt: {prompt}\n")
    return prompt


def transform_image(pipe, processor, blip_model, season):
    if not os.path.exists(IMAGE_PATH):
        print(f"Image '{IMAGE_PATH}' not found.")
        print("Please upload your image to the codespace folder.")
        return

    print(f"\nLoading image: {IMAGE_PATH}")
    original = Image.open(IMAGE_PATH).convert("RGB")
    original_resized = original.resize((512, 512))

    # Step 1: Auto recognize image content
    caption = recognize_image(original_resized, processor, blip_model)

    # Step 2: Auto detect art style
    art_style = detect_art_style(original_resized)

    # Step 3: Build smart prompt automatically
    prompt = build_prompt(caption, season, art_style)

    # Step 4: Transform with Stable Diffusion
    print(f"Transforming image to {season}...")
    print("This will take 5-15 minutes on CPU. Please wait...\n")

    result = pipe(
        prompt=prompt,
        negative_prompt=NEGATIVE_PROMPT,
        image=original_resized,
        strength=0.80,
        guidance_scale=10.0,
        num_inference_steps=40,
    ).images[0]

    # Save outputs
    output_name = f"output_{season}.png"
    result.save(output_name)
    print(f"Saved as '{output_name}'")

    comparison = Image.new("RGB", (1024, 512))
    comparison.paste(original_resized, (0, 0))
    comparison.paste(result, (512, 0))
    comparison_name = f"comparison_{season}.png"
    comparison.save(comparison_name)
    print(f"Comparison saved as '{comparison_name}'")
    print("\nDone! Open the files in file explorer to view.")


def main():
    print("=" * 55)
    print("   Smart Season Transformer — Auto Image Recognition")
    print("=" * 55)
    print("\nThis program will:")
    print("  1. Automatically READ and UNDERSTAND your image")
    print("  2. Detect if it is anime or realistic style")
    print("  3. Transform it to the season you choose")
    print("  4. Keep the same scene, objects and composition")

    # Load both models once
    processor, blip_model = load_captioner()
    pipe = load_diffusion()

    while True:
        print("\nSeasons available: winter, autumn, spring, summer")
        print("Type 'quit' to exit")
        season = input("\nEnter season: ").strip().lower()

        if season == "quit":
            print("Goodbye!")
            break

        if season not in SEASON_STYLES:
            print(f"'{season}' not valid. Choose from: winter, autumn, spring, summer")
            continue

        transform_image(pipe, processor, blip_model, season)

        again = input("\nTry another season? (yes/no): ").strip().lower()
        if again != "yes":
            print("Goodbye!")
            break


if __name__ == "__main__":
    main()