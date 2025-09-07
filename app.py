"""
Enhanced Agentic AI Logo Animator - Free GIF Creator with Working Video Generation
Uses Ollama with Llama 2 for intelligent logo analysis and animation planning
Includes working Hugging Face models for advanced video generation
No API keys required - completely free solution
"""
# /Users/ronel/Downloads/datashare/curify_logo.png

import os
import sys
import json
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps
import requests
from pathlib import Path
import cv2
from typing import List, Dict, Tuple, Optional
import logging
from datetime import datetime
import time



# Check for Hugging Face libraries
# try:
import torch
import diffusers
from diffusers import (
    DiffusionPipeline, 
    StableVideoDiffusionPipeline,
    I2VGenXLPipeline,
    AnimateDiffPipeline,
    MotionAdapter,
    DPMSolverMultistepScheduler
)
from diffusers.utils import load_image, export_to_video, export_to_gif
import imageio
HF_AVAILABLE = True

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class OllamaAgent:
    """Agent that uses Ollama/Llama 2 for intelligent decision making"""
    
    def __init__(self, base_url: str = "http://localhost:11434"):
        self.base_url = base_url
        self.model = "llama2:latest"
        
    def is_available(self) -> bool:
        """Check if Ollama is running and accessible"""
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            return response.status_code == 200
        except:
            return False
    
    def query(self, prompt: str, system_prompt: str = "") -> str:
        """Query the Llama 2 model through Ollama"""
        try:
            payload = {
                "model": self.model,
                "prompt": prompt,
                "system": system_prompt,
                "stream": False,
                "options": {
                    "temperature": 0.7,
                    "top_p": 0.9,
                    "num_predict": 200  # Limit response length
                }
            }
            
            response = requests.post(
                f"{self.base_url}/api/generate",
                json=payload,
                timeout=60
            )
            
            if response.status_code == 200:
                return response.json()["response"]
            else:
                logger.error(f"Ollama query failed: {response.status_code}")
                return ""
        except Exception as e:
            logger.error(f"I2VGen-XL generation failed: {e}")
            return False
    
    def _generate_with_animatediff(self, image: Image.Image, plan: Dict, output_path: str) -> bool:
        """Generate video using AnimateDiff"""
        try:
            print("  - Generating with AnimateDiff...")
            
            # AnimateDiff works with prompts, so we'll use text-to-video
            frames = self.animatediff_pipe(
                prompt=plan.get("prompt", "smooth logo animation"),
                negative_prompt=plan.get("negative_prompt", ""),
                num_frames=plan.get("num_frames", 16),
                guidance_scale=plan.get("guidance_scale", 7.5),
                num_inference_steps=25,
                generator=torch.manual_seed(42)
            ).frames[0]
            
            export_to_video(frames, output_path, fps=8)
            
            gif_path = output_path.replace('.mp4', '.gif')
            export_to_gif(frames, gif_path, fps=8)
            
            print(f"  ✅ Video saved: {output_path}")
            return True
            
        except Exception as e:
            logger.error(f"AnimateDiff generation failed: {e}")
            return False

class AgenticLogoAnimator:
    """Main agentic system that coordinates logo analysis and animation"""
    
    def __init__(self, enable_huggingface: bool = False):
        self.enable_huggingface = enable_huggingface
        self.agent = OllamaAgent()
        self.analyzer = LogoAnalyzer(self.agent)
        self.planner = AnimationPlanner(self.agent)
        self.animator = LogoAnimator()
        self.video_generator = None
        
        if self.enable_huggingface and HF_AVAILABLE:
            print("\n🔍 Initializing Hugging Face video generation...")
            self.video_generator = VideoGenerator()
            
            # Try to initialize at least one model
            models_tried = []
            models_success = []
            
            # Try SVD first (most reliable for image-to-video)
            if self.video_generator.initialize_svd():
                models_success.append("SVD")
            models_tried.append("SVD")
            
            # Try I2VGen-XL if SVD failed
            if not models_success and self.video_generator.initialize_i2vgenxl():
                models_success.append("I2VGen-XL")
            models_tried.append("I2VGen-XL")
            
            # Try AnimateDiff as fallback
            if not models_success and self.video_generator.initialize_animatediff():
                models_success.append("AnimateDiff")
            models_tried.append("AnimateDiff")
            
            if models_success:
                print(f"✅ Video generation ready with: {', '.join(models_success)}")
            else:
                print(f"❌ Failed to initialize any video models (tried: {', '.join(models_tried)})")
                print("   Falling back to GIF-only mode")
                self.video_generator = None
    
    def setup(self) -> bool:
        """Setup and verify all components are ready"""
        print("🚀 Initializing Enhanced Agentic Logo Animator...")
        
        # Check Ollama availability
        if not self.agent.is_available():
            print("❌ Ollama is not running or not accessible at localhost:11434")
            print("   Please install and start Ollama with: ollama serve")
            print("   Then install Llama 2: ollama pull llama2:latest")
            return False
        
        print("✅ Ollama connection established")
        
        # Test model availability
        test_response = self.agent.query("Hello", "Respond with just 'OK'")
        if "OK" not in test_response.upper():
            print("❌ Llama 2 model not responding correctly")
            print("   Please ensure llama2:latest is installed: ollama pull llama2:latest")
            return False
        
        print("✅ Llama 2 model ready")
        
        if self.video_generator:
            print(f"✅ Video generation ready with models: {', '.join(self.video_generator.initialized_models)}")
        
        print("✅ System initialized successfully!")
        return True
    
    def animate_logo(self, input_path: str, output_path: str = None) -> bool:
        """Main method to animate a logo with AI guidance"""
        
        if not os.path.exists(input_path):
            logger.error(f"Input file not found: {input_path}")
            return False
        
        if output_path is None:
            base_name = Path(input_path).stem
            output_path = f"{base_name}_animated.gif"
        
        try:
            print(f"🔍 Analyzing logo: {input_path}")
            analysis = self.analyzer.analyze_image(input_path)
            
            if not analysis:
                logger.error("Failed to analyze image")
                return False
            
            print(f"📊 Analysis complete")
            print(f"   - Style: {analysis.get('brand_style', 'unknown')}")
            print(f"   - Features: {', '.join(analysis.get('key_features', [])[:3])}")
            print(f"   - Complexity: {analysis.get('complexity', 0):.3f}")
            
            print("🤖 AI planning animation strategy...")
            plan = self.planner.plan_animation(analysis)
            
            print(f"🎬 Animation plan: {plan['animation_type']} - {plan.get('reason', '')}")
            
            print(f"🎨 Creating {plan['duration']} frame animation...")
            success = self.animator.create_animation(input_path, plan, output_path)
            
            if success:
                print(f"✅ Animation complete! Saved to: {output_path}")
                return True
            else:
                print("❌ Animation failed")
                return False
            
        except Exception as e:
            logger.error(f"Error in animation process: {e}")
            return False
    
    def create_ai_video(self, input_path: str, output_path: str = None) -> bool:
        """Create AI-generated video animation"""
        
        if not self.video_generator:
            print("❌ Video generation not available. Please enable Hugging Face features.")
            return False
        
        if not os.path.exists(input_path):
            logger.error(f"Input file not found: {input_path}")
            return False
        
        if output_path is None:
            base_name = Path(input_path).stem
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = f"{base_name}_ai_video_{timestamp}.mp4"
        
        try:
            print(f"🔍 Analyzing logo for video generation: {input_path}")
            analysis = self.analyzer.analyze_image(input_path)
            
            if not analysis:
                logger.error("Failed to analyze image")
                return False
            
            print(f"📊 Analysis complete - Style: {analysis.get('brand_style')}")
            
            print("🤖 Planning AI video animation...")
            video_plan = self.planner.plan_video_animation(analysis)
            
            print(f"🎬 Video concept: {video_plan.get('prompt', 'smooth animation')}")
            
            print("🎥 Generating AI video (this may take several minutes)...")
            success = self.video_generator.generate_video_from_image(
                input_path, video_plan, output_path
            )
            
            if success:
                print(f"✅ AI video complete! Saved to: {output_path}")
                return True
            else:
                print("❌ AI video generation failed")
                return False
            
        except Exception as e:
            logger.error(f"Error in AI video generation: {e}")
            return False
    
    def batch_animate(self, input_dir: str, output_dir: str = None, include_video: bool = False) -> int:
        """Animate all logos in a directory"""
        
        if output_dir is None:
            output_dir = "animated_logos"
        
        Path(output_dir).mkdir(exist_ok=True)
        
        supported_formats = ('.png', '.jpg', '.jpeg', '.gif', '.bmp', '.tiff')
        image_files = [f for f in Path(input_dir).glob('*') if f.suffix.lower() in supported_formats]
        
        if not image_files:
            print(f"No supported image files found in {input_dir}")
            return 0
        
        successful = 0
        print(f"🎯 Found {len(image_files)} logos to animate")
        
        for i, image_file in enumerate(image_files, 1):
            print(f"\n[{i}/{len(image_files)}] Processing {image_file.name}")
            
            # Create GIF animation
            gif_output = Path(output_dir) / f"{image_file.stem}_animated.gif"
            if self.animate_logo(str(image_file), str(gif_output)):
                successful += 1
                
                # Create AI video if requested and available
                if include_video and self.video_generator:
                    video_output = Path(output_dir) / f"{image_file.stem}_ai_video.mp4"
                    print(f"  🎥 Creating AI video...")
                    self.create_ai_video(str(image_file), str(video_output))
            
            time.sleep(1)  # Brief pause between animations
        
        print(f"\n🎉 Batch complete! {successful}/{len(image_files)} animations created")
        return successful

def check_dependencies():
    """Check and report on available dependencies"""
    print("🔍 Checking dependencies...")
    
    # Basic dependencies
    required_basic = ['PIL', 'cv2', 'numpy', 'requests']
    missing_basic = []
    
    for dep in required_basic:
        try:
            __import__(dep)
            print(f"  ✅ {dep}")
        except ImportError:
            missing_basic.append(dep)
            print(f"  ❌ {dep}")
    
    # HuggingFace dependencies
    if HF_AVAILABLE:
        print("  ✅ Hugging Face libraries (torch, diffusers)")
        print("  ✅ Advanced AI video generation available")
    else:
        print("  ❌ Hugging Face libraries not available")
        print("  ℹ️  Install with: pip install torch diffusers transformers")
    
    # GPU support
    if HF_AVAILABLE:
        if torch.cuda.is_available():
            print(f"  ✅ CUDA GPU support (Device: {torch.cuda.get_device_name()})")
        else:
            print("  ⚠️  CPU only (GPU recommended for video generation)")
    
    if missing_basic:
        print(f"\n❌ Missing required dependencies: {', '.join(missing_basic)}")
        print("Please install them with: pip install pillow opencv-python numpy requests")
        return False
    
    print("\n✅ All basic dependencies satisfied")
    return True

class LogoAnalyzer:
    """Analyzes logos to extract features and characteristics"""
    
    def __init__(self, agent: OllamaAgent):
        self.agent = agent
    
    def analyze_image(self, image_path: str) -> Dict:
        """Analyze logo image to extract key features"""
        try:
            # Open image and ensure it's loaded correctly
            try:
                img = Image.open(image_path)
                if img is None:
                    raise ValueError("Failed to load image")
            except Exception as e:
                logger.error(f"Failed to open image: {e}")
                return {}
            
            # Convert to RGB/RGBA as needed
            try:
                if img.mode == 'P':
                    img = img.convert('RGBA')
                elif img.mode != 'RGB' and img.mode != 'RGBA':
                    img = img.convert('RGB')
            except Exception as e:
                logger.error(f"Error converting image: {e}")
                return {}
            
            # Convert to numpy array
            try:
                img_array = np.array(img)
                if img_array.size == 0:
                    raise ValueError("Empty image array")
                    
                height, width = img_array.shape[0], img_array.shape[1]
                if height == 0 or width == 0:
                    raise ValueError(f"Invalid image dimensions: {width}x{height}")
                    
            except Exception as e:
                logger.error(f"Error processing image array: {e}")
                return {}
            
            # Check for transparency
            has_alpha = len(img_array.shape) > 2 and img_array.shape[2] == 4
            
            # Prepare grayscale version for analysis
            try:
                if has_alpha:
                    # Handle transparency by compositing over white background
                    background = Image.new('RGB', img.size, (255, 255, 255))
                    background.paste(img, mask=img.split()[3] if img.mode == 'RGBA' else None)
                    gray = cv2.cvtColor(np.array(background), cv2.COLOR_RGB2GRAY)
                else:
                    gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
                    
                if gray is None or gray.size == 0:
                    raise ValueError("Failed to convert image to grayscale")
                    
            except Exception as e:
                logger.error(f"Error in grayscale conversion: {e}")
                return {}
            
            # Calculate brightness (0-255)
            try:
                brightness = float(np.mean(gray))
            except:
                brightness = 128.0  # Default value
                
            # Calculate complexity (edge density)
            try:
                edges = cv2.Canny(gray, 50, 150)
                if edges.size > 0:
                    complexity = float(np.sum(edges > 0) / (width * height))
                else:
                    complexity = 0.1  # Default for simple images
            except:
                complexity = 0.1
                
            # Get dominant colors
            try:
                colors = self._extract_dominant_colors(img_array)
            except Exception as e:
                logger.warning(f"Color extraction failed: {e}")
                colors = [(100, 100, 100)]  # Default gray
                
            # Get AI analysis
            try:
                ai_analysis = self._ai_analyze_logo(image_path)
            except Exception as e:
                logger.warning(f"AI analysis failed: {e}")
                ai_analysis = {"description": "", "features": [], "style": "modern"}
            
            # Detect shapes
            try:
                shapes = self._detect_shapes(edges)
            except Exception as e:
                logger.warning(f"Shape detection failed: {e}")
                shapes = {"circles": 0, "rectangles": 0, "triangles": 0, "complex": 0}
            
            # Detect if text-heavy
            try:
                is_text_heavy = self._detect_text_heavy(gray)
            except Exception as e:
                logger.warning(f"Text detection failed: {e}")
                is_text_heavy = False
            
            return {
                "dimensions": (width, height),
                "aspect_ratio": width / height,
                "has_transparency": has_alpha,
                "dominant_colors": colors,
                "brightness": brightness,
                "complexity": complexity,
                "is_text_heavy": is_text_heavy,
                "geometric_shapes": shapes,
                "ai_description": ai_analysis.get("description", ""),
                "key_features": ai_analysis.get("features", []),
                "brand_style": ai_analysis.get("style", "modern")
            }
            
        except Exception as e:
            logger.error(f"Error analyzing image: {e}")
            return analysis
    
    def _ai_analyze_logo(self, image_path: str) -> Dict:
        """Use AI to analyze logo characteristics"""
        try:
            # Simple image properties for AI context
            img = Image.open(image_path)
            w, h = img.size
            
            prompt = f"""
            Analyze a logo image with dimensions {w}x{h}.
            Provide a brief analysis in this exact JSON format:
            {{"description": "brief description", "features": ["feature1", "feature2"], "style": "modern/classic/tech/artistic"}}
            
            Focus on:
            1. Main visual elements
            2. Style characteristics  
            3. Animation potential
            
            Keep response under 50 words total.
            """
            
            response = self.agent.query(prompt, "You analyze logos and provide JSON responses.")
            
            # Extract JSON
            try:
                json_start = response.find('{')
                json_end = response.rfind('}') + 1
                if json_start != -1 and json_end != -1:
                    json_str = response[json_start:json_end]
                    return json.loads(json_str)
            except:
                pass
                
        except Exception as e:
            logger.warning(f"AI analysis failed: {e}")
        
        return {"description": "logo", "features": ["geometric"], "style": "modern"}
    
    def _extract_dominant_colors(self, img_array: np.ndarray, k: int = 3) -> List[Tuple[int, int, int]]:
        """Extract dominant colors using simple clustering"""
        try:
            # Ensure we're working with uint8 data
            if img_array.dtype != np.uint8:
                img_array = img_array.astype(np.uint8, copy=False)
                
            # Convert to RGB if needed (handles RGBA, etc.)
            if img_array.shape[-1] > 3:
                img_array = img_array[..., :3]
                
            pixels = img_array.reshape(-1, 3)
            
            # Use color quantization to reduce colors
            pixels_float = pixels.astype(np.float32) / 255.0
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
            _, labels, centers = cv2.kmeans(
                pixels_float, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS
            )
            
            # Convert centers back to 0-255 range
            centers = np.uint8(centers * 255.0)
            
            # Get the most common colors
            counts = np.bincount(labels.flatten())
            colors = centers[np.argsort(-counts)][:k]
            
            return [tuple(map(int, color)) for color in colors]
            
        except Exception as e:
            logger.warning(f"Color extraction failed, using fallback: {e}")
            # Fallback to simple average color
            avg_color = np.mean(img_array.reshape(-1, 3), axis=0).astype(int)
            return [tuple(avg_color)]
    
    def _detect_text_heavy(self, gray_img: np.ndarray) -> bool:
        """Detect if logo is text-heavy using edge density patterns"""
        sobel_x = cv2.Sobel(gray_img, cv2.CV_64F, 1, 0, ksize=3)
        horizontal_edges = np.sum(np.abs(sobel_x) > 50)
        total_pixels = gray_img.shape[0] * gray_img.shape[1]
        
        return horizontal_edges / total_pixels > 0.05
    
    def _detect_shapes(self, edges: np.ndarray) -> Dict[str, int]:
        """Detect geometric shapes in the logo"""
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        shapes = {"circles": 0, "rectangles": 0, "triangles": 0, "complex": 0}
        
        for contour in contours:
            if cv2.contourArea(contour) < 100:
                continue
                
            epsilon = 0.02 * cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, epsilon, True)
            
            vertices = len(approx)
            
            if vertices == 3:
                shapes["triangles"] += 1
            elif vertices == 4:
                shapes["rectangles"] += 1
            elif vertices > 8:
                area = cv2.contourArea(contour)
                perimeter = cv2.arcLength(contour, True)
                if perimeter > 0:
                    circularity = 4 * np.pi * area / (perimeter * perimeter)
                    if circularity > 0.7:
                        shapes["circles"] += 1
                    else:
                        shapes["complex"] += 1
            else:
                shapes["complex"] += 1
        
        return shapes

class AnimationPlanner:
    """Uses AI to plan appropriate animations for logos"""
    
    def __init__(self, agent: OllamaAgent):
        self.agent = agent
    
    def plan_animation(self, analysis: Dict) -> Dict:
        """Use AI to determine the best animation strategy"""
        
        system_prompt = """You are an expert in logo animation. Respond only with valid JSON."""
        
        prompt = f"""
        Logo Analysis:
        - Style: {analysis.get('brand_style', 'modern')}
        - Features: {analysis.get('key_features', [])}
        - Complexity: {analysis.get('complexity', 0.1):.3f}
        - Text Heavy: {analysis.get('is_text_heavy', False)}
        
        Recommend ONE animation from: [rotate, pulse, slide, bounce, fade, glow, shake, wave]
        
        JSON format:
        {{"animation_type": "type", "duration": 30-80, "intensity": 0.2-0.8, "direction": "cw/up/in", "reason": "brief explanation"}}
        """
        
        response = self.agent.query(prompt, system_prompt)
        
        try:
            json_start = response.find('{')
            json_end = response.rfind('}') + 1
            if json_start != -1 and json_end != -1:
                json_str = response[json_start:json_end]
                plan = json.loads(json_str)
            else:
                raise ValueError("No JSON found")
                
        except Exception as e:
            logger.warning(f"Failed to parse AI response: {e}")
            plan = self._fallback_planning(analysis)
        
        return self._validate_plan(plan)
    
    def plan_video_animation(self, analysis: Dict) -> Dict:
        """Plan animation specifically for video generation"""
        
        prompt = f"""
        Create a video animation prompt for a {analysis.get('brand_style', 'modern')} logo.
        Features: {analysis.get('key_features', [])}
        
        Generate a 10-15 word prompt for smooth logo animation.
        Focus on: movement, lighting, professional effects.
        
        Examples:
        - "smooth rotation with glowing edges and fade transitions"
        - "elegant pulse animation with soft lighting effects"
        - "professional slide motion with subtle glow"
        
        Respond with just the prompt, no quotes.
        """
        
        response = self.agent.query(prompt, "Create concise animation prompts.")
        
        # Clean and limit the response
        prompt_text = response.strip().strip('"\'').replace('\n', ' ')
        words = prompt_text.split()
        if len(words) > 15:
            prompt_text = ' '.join(words[:15])
        
        return {
            "prompt": prompt_text,
            "negative_prompt": "blurry, distorted, pixelated, low quality, artifacts",
            "num_frames": 16,
            "guidance_scale": 7.5,
            "motion_bucket_id": 127  # For SVD
        }
    
    def _fallback_planning(self, analysis: Dict) -> Dict:
        """Fallback animation planning without AI"""
        complexity = analysis.get('complexity', 0.1)
        is_text_heavy = analysis.get('is_text_heavy', False)
        
        if is_text_heavy:
            return {
                "animation_type": "slide",
                "duration": 40,
                "intensity": 0.3,
                "direction": "up",
                "reason": "Text-heavy logo works well with slide"
            }
        elif complexity < 0.05:
            return {
                "animation_type": "rotate",
                "duration": 60,
                "intensity": 0.5,
                "direction": "cw",
                "reason": "Simple logo can handle rotation"
            }
        else:
            return {
                "animation_type": "pulse",
                "duration": 50,
                "intensity": 0.4,
                "direction": "in",
                "reason": "Complex logo benefits from pulse"
            }
    
    def _validate_plan(self, plan: Dict) -> Dict:
        """Validate and sanitize animation plan"""
        valid_animations = ["rotate", "pulse", "slide", "bounce", "fade", "glow", "shake", "wave"]
        valid_directions = ["cw", "ccw", "up", "down", "left", "right", "in", "out"]
        
        plan["animation_type"] = plan.get("animation_type", "pulse")
        if plan["animation_type"] not in valid_animations:
            plan["animation_type"] = "pulse"
        
        plan["duration"] = max(20, min(100, int(plan.get("duration", 50))))
        plan["intensity"] = max(0.1, min(1.0, float(plan.get("intensity", 0.5))))
        
        plan["direction"] = plan.get("direction", "in")
        if plan["direction"] not in valid_directions:
            plan["direction"] = "in"
        
        return plan

class LogoAnimator:
    """Creates animated GIFs from logos based on AI-planned animations"""
    
    def __init__(self):
        self.temp_frames = []
    
    def create_animation(self, image_path: str, plan: Dict, output_path: str) -> bool:
        """Create animated GIF based on the animation plan"""
        try:
            base_img = Image.open(image_path)
            if base_img.mode != 'RGBA':
                base_img = base_img.convert('RGBA')
            
            animation_type = plan["animation_type"]
            duration = plan["duration"]
            intensity = plan["intensity"]
            direction = plan["direction"]
            
            frames = []
            
            if animation_type == "rotate":
                frames = self._create_rotation_frames(base_img, duration, direction)
            elif animation_type == "pulse":
                frames = self._create_pulse_frames(base_img, duration, intensity, direction)
            elif animation_type == "slide":
                frames = self._create_slide_frames(base_img, duration, intensity, direction)
            elif animation_type == "bounce":
                frames = self._create_bounce_frames(base_img, duration, intensity, direction)
            elif animation_type == "fade":
                frames = self._create_fade_frames(base_img, duration, intensity)
            elif animation_type == "glow":
                frames = self._create_glow_frames(base_img, duration, intensity)
            elif animation_type == "shake":
                frames = self._create_shake_frames(base_img, duration, intensity)
            elif animation_type == "wave":
                frames = self._create_wave_frames(base_img, duration, intensity)
            else:
                frames = [base_img] * 10
            
            if frames:
                frames[0].save(
                    output_path,
                    save_all=True,
                    append_images=frames[1:],
                    duration=80,  # 80ms per frame for smooth animation
                    loop=0,
                    optimize=True
                )
                logger.info(f"Animation saved to {output_path}")
                return True
            
        except Exception as e:
            logger.error(f"Error creating animation: {e}")
            return False
        
        return False
    
    def _create_rotation_frames(self, img: Image.Image, duration: int, direction: str) -> List[Image.Image]:
        """Create rotation animation frames"""
        frames = []
        angles = np.linspace(0, 360 if direction == "cw" else -360, duration)
        
        for angle in angles:
            rotated = img.rotate(angle, expand=False)
            frames.append(rotated)
        
        return frames
    
    def _create_pulse_frames(self, img: Image.Image, duration: int, intensity: float, direction: str) -> List[Image.Image]:
        """Create pulsing scale animation frames"""
        frames = []
        base_scale = 1.0
        max_scale = 1.0 + intensity * 0.3
        min_scale = max(0.7, 1.0 - intensity * 0.2)
        
        if direction == "in":
            scales = np.concatenate([
                np.linspace(base_scale, max_scale, duration//2),
                np.linspace(max_scale, base_scale, duration//2)
            ])
        else:
            scales = np.concatenate([
                np.linspace(base_scale, min_scale, duration//2),
                np.linspace(min_scale, base_scale, duration//2)
            ])
        
        for scale in scales:
            w, h = img.size
            new_w, new_h = int(w * scale), int(h * scale)
            scaled = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
            
            canvas = Image.new('RGBA', (w, h), (0, 0, 0, 0))
            offset_x = (w - new_w) // 2
            offset_y = (h - new_h) // 2
            canvas.paste(scaled, (offset_x, offset_y), scaled)
            frames.append(canvas)
        
        return frames
    
    def _create_slide_frames(self, img: Image.Image, duration: int, intensity: float, direction: str) -> List[Image.Image]:
        """Create sliding animation frames"""
        frames = []
        w, h = img.size
        max_offset = int(min(w, h) * intensity * 0.1)
        
        if direction in ["up", "down"]:
            offsets = np.sin(np.linspace(0, 4*np.pi, duration)) * max_offset
            if direction == "down":
                offsets = -offsets
            
            for offset in offsets:
                canvas = Image.new('RGBA', (w, h), (0, 0, 0, 0))
                canvas.paste(img, (0, int(offset)), img)
                frames.append(canvas)
        else:
            offsets = np.sin(np.linspace(0, 4*np.pi, duration)) * max_offset
            if direction == "left":
                offsets = -offsets
            
            for offset in offsets:
                canvas = Image.new('RGBA', (w, h), (0, 0, 0, 0))
                canvas.paste(img, (int(offset), 0), img)
                frames.append(canvas)
        
        return frames
    
    def _create_bounce_frames(self, img: Image.Image, duration: int, intensity: float, direction: str) -> List[Image.Image]:
        """Create bouncing animation frames"""
        frames = []
        w, h = img.size
        max_bounce = int(h * intensity * 0.15)
        
        t = np.linspace(0, 2*np.pi, duration)
        bounce_curve = np.abs(np.sin(t)) * max_bounce
        
        for bounce in bounce_curve:
            canvas = Image.new('RGBA', (w, h + max_bounce), (0, 0, 0, 0))
            y_pos = int(max_bounce - bounce) if direction == "up" else int(bounce)
            canvas.paste(img, (0, y_pos), img)
            frames.append(canvas.crop((0, 0, w, h)))
        
        return frames
    
    def _create_fade_frames(self, img: Image.Image, duration: int, intensity: float) -> List[Image.Image]:
        """Create fade animation frames"""
        frames = []
        
        min_alpha = max(0.3, 1.0 - intensity)
        alphas = np.concatenate([
            np.linspace(1.0, min_alpha, duration//2),
            np.linspace(min_alpha, 1.0, duration//2)
        ])
        
        for alpha in alphas:
            faded = img.copy()
            if faded.mode == 'RGBA':
                alpha_channel = np.array(faded.split()[-1])
                alpha_channel = (alpha_channel * alpha).astype(np.uint8)
                faded.putalpha(Image.fromarray(alpha_channel))
            else:
                faded.putalpha(int(255 * alpha))
            frames.append(faded)
        
        return frames
    
    def _create_glow_frames(self, img: Image.Image, duration: int, intensity: float) -> List[Image.Image]:
        """Create glowing effect animation frames"""
        frames = []
        
        glow_strengths = np.sin(np.linspace(0, 4*np.pi, duration)) * intensity
        
        for strength in glow_strengths:
            if strength > 0:
                glow = img.filter(ImageFilter.GaussianBlur(radius=2))
                enhancer = ImageEnhance.Brightness(glow)
                glow = enhancer.enhance(1 + strength * 0.5)
                
                result = Image.alpha_composite(glow, img)
                frames.append(result)
            else:
                frames.append(img.copy())
        
        return frames
    
    def _create_shake_frames(self, img: Image.Image, duration: int, intensity: float) -> List[Image.Image]:
        """Create shake animation frames"""
        frames = []
        w, h = img.size
        max_shake = max(1, int(min(w, h) * intensity * 0.02))
        
        for i in range(duration):
            offset_x = np.random.randint(-max_shake, max_shake + 1)
            offset_y = np.random.randint(-max_shake, max_shake + 1)
            
            canvas = Image.new('RGBA', (w, h), (0, 0, 0, 0))
            canvas.paste(img, (offset_x, offset_y), img)
            frames.append(canvas)
        
        return frames
    
    def _create_wave_frames(self, img: Image.Image, duration: int, intensity: float) -> List[Image.Image]:
        """Create wave distortion animation frames"""
        frames = []
        w, h = img.size
        img_array = np.array(img)
        
        for i in range(duration):
            wave_phase = (i / duration) * 2 * np.pi
            distorted = img_array.copy()
            
            wave_amplitude = max(1, int(intensity * 5))
            for y in range(h):
                wave_offset = int(wave_amplitude * np.sin(wave_phase + y * 0.1))
                if wave_offset != 0:
                    distorted[y] = np.roll(distorted[y], wave_offset, axis=0)
            
            frames.append(Image.fromarray(distorted))
        
        return frames

class VideoGenerator:
    """Advanced video generation using Hugging Face models"""
    
    def __init__(self):
        self.svd_pipe = None
        self.i2v_pipe = None
        self.animatediff_pipe = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.initialized_models = []
    
    def initialize_svd(self):
        """Initialize Stable Video Diffusion"""
        try:
            print("  - Loading Stable Video Diffusion (SVD)...")
            self.svd_pipe = StableVideoDiffusionPipeline.from_pretrained(
                "stabilityai/stable-video-diffusion-img2vid-xt",
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                variant="fp16" if self.device == "cuda" else None
            )
            
            if self.device == "cuda":
                self.svd_pipe = self.svd_pipe.to("cuda")
                # Enable memory efficient attention
                self.svd_pipe.enable_model_cpu_offload()
                self.svd_pipe.enable_vae_slicing()
            
            self.initialized_models.append("SVD")
            print("  ✅ SVD loaded successfully")
            return True
            
        except Exception as e:
            print(f"  ❌ Failed to load SVD: {e}")
            return False
    
    def initialize_i2vgenxl(self):
        """Initialize I2VGen-XL"""
        try:
            print("  - Loading I2VGen-XL...")
            self.i2v_pipe = I2VGenXLPipeline.from_pretrained(
                "ali-vilab/i2vgen-xl",
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                variant="fp16" if self.device == "cuda" else None
            )
            
            if self.device == "cuda":
                self.i2v_pipe = self.i2v_pipe.to("cuda")
                self.i2v_pipe.enable_model_cpu_offload()
                self.i2v_pipe.enable_vae_slicing()
            
            self.initialized_models.append("I2VGen-XL")
            print("  ✅ I2VGen-XL loaded successfully")
            return True
            
        except Exception as e:
            print(f"  ❌ Failed to load I2VGen-XL: {e}")
            return False
    
    def initialize_animatediff(self):
        """Initialize AnimateDiff"""
        try:
            print("  - Loading AnimateDiff...")
            adapter = MotionAdapter.from_pretrained(
                "guoyww/animatediff-motion-adapter-v1-5-2",
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32
            )
            
            self.animatediff_pipe = AnimateDiffPipeline.from_pretrained(
                "runwayml/stable-diffusion-v1-5",
                motion_adapter=adapter,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32
            )
            
            self.animatediff_pipe.scheduler = DPMSolverMultistepScheduler.from_config(
                self.animatediff_pipe.scheduler.config
            )
            
            if self.device == "cuda":
                self.animatediff_pipe = self.animatediff_pipe.to("cuda")
                self.animatediff_pipe.enable_vae_slicing()
                self.animatediff_pipe.enable_model_cpu_offload()
            
            self.initialized_models.append("AnimateDiff")
            print("  ✅ AnimateDiff loaded successfully")
            return True
            
        except Exception as e:
            print(f"  ❌ Failed to load AnimateDiff: {e}")
            return False
    
    def generate_video_from_image(self, image_path: str, plan: Dict, output_path: str) -> bool:
        """Generate video from image using the best available model"""
        
        try:
            image = load_image(image_path)
            
            # Try SVD first (best for image-to-video)
            if self.svd_pipe is not None:
                return self._generate_with_svd(image, plan, output_path)
            
            # Try I2VGen-XL
            elif self.i2v_pipe is not None:
                return self._generate_with_i2vgenxl(image, plan, output_path)
            
            # Try AnimateDiff as fallback
            elif self.animatediff_pipe is not None:
                return self._generate_with_animatediff(image, plan, output_path)
            
            else:
                print("❌ No video generation models available")
                return False
                
        except Exception as e:
            logger.error(f"Video generation failed: {e}")
            return False
    
    def _generate_with_svd(self, image: Image.Image, plan: Dict, output_path: str) -> bool:
        """Generate video using Stable Video Diffusion"""
        try:
            print("  - Generating with Stable Video Diffusion...")
            
            # Resize image for SVD requirements
            image = image.resize((1024, 576))
            
            frames = self.svd_pipe(
                image=image,
                decode_chunk_size=8,
                generator=torch.manual_seed(42),
                motion_bucket_id=plan.get("motion_bucket_id", 127),
                noise_aug_strength=0.1,
                num_frames=plan.get("num_frames", 16)
            ).frames[0]
            
            # Save as MP4
            export_to_video(frames, output_path, fps=8)
            
            # Also save as GIF
            gif_path = output_path.replace('.mp4', '.gif')
            export_to_gif(frames, gif_path, fps=8)
            
            print(f"  ✅ Video saved: {output_path}")
            print(f"  ✅ GIF saved: {gif_path}")
            return True
            
        except Exception as e:
            logger.error(f"SVD generation failed: {e}")
            return False
    
    def _generate_with_i2vgenxl(self, image: Image.Image, plan: Dict, output_path: str) -> bool:
        """Generate video using I2VGen-XL"""
        try:
            print("  - Generating with I2VGen-XL...")
            
            # Resize for I2VGen-XL
            image = image.resize((1280, 720))
            
            frames = self.i2v_pipe(
                prompt=plan.get("prompt", "smooth logo animation"),
                image=image,
                num_inference_steps=50,
                negative_prompt=plan.get("negative_prompt", ""),
                guidance_scale=plan.get("guidance_scale", 7.5),
                num_frames=plan.get("num_frames", 16),
                generator=torch.manual_seed(42)
            ).frames[0]
            
            export_to_video(frames, output_path, fps=8)
            
            gif_path = output_path.replace('.mp4', '.gif')
            export_to_gif(frames, gif_path, fps=8)
            
            print(f"  ✅ Video saved: {output_path}")
            return True
            
        except Exception as e:
            logger.error(f"I2VGen-XL generation failed: {e}")
            return False
            

def main():
    """Enhanced main entry point with working video generation"""
    
    print("🎨 ENHANCED AGENTIC LOGO ANIMATOR v2.0")
    print("AI-Powered Animation with Ollama + Working Video Generation")
    print("="*70)
    
    if not check_dependencies():
        return
    
    # Ask user about video generation
    use_video = False
    if HF_AVAILABLE:
        while True:
            choice = input("\nEnable AI video generation? (y/n): ").lower().strip()
            if choice in ['y', 'yes']:
                use_video = True
                break
            elif choice in ['n', 'no']:
                break
            else:
                print("Please enter 'y' or 'n'")
    
    animator = AgenticLogoAnimator(enable_huggingface=use_video)
    
    if not animator.setup():
        print("Setup failed. Please check your installation.")
        return
    
    print("\n" + "="*70)
    
    while True:
        print(f"\n{'='*50}")
        print("\nOptions:")
        print("1. Animate single logo (GIF)")
        print("2. Batch animate directory")
        if animator.video_generator:
            print("3. Create AI video from logo")
            print("4. Batch with AI videos")
            print("5. Exit")
        else:
            print("3. Exit")
        
        max_option = 5 if animator.video_generator else 3
        
        try:
            choice = input(f"\nSelect option (1-{max_option}): ").strip()
            
            if choice == "1":
                input_path = input("Enter logo file path: ").strip().strip('"')
                if input_path and os.path.exists(input_path):
                    print()
                    animator.animate_logo(input_path)
                else:
                    print("❌ File not found!")
            
            elif choice == "2":
                input_dir = input("Enter directory path: ").strip().strip('"')
                if input_dir and os.path.exists(input_dir):
                    include_videos = False
                    if animator.video_generator:
                        video_choice = input("Also create AI videos? (y/n): ").lower().strip()
                        include_videos = video_choice in ['y', 'yes']
                    
                    print()
                    animator.batch_animate(input_dir, include_video=include_videos)
                else:
                    print("❌ Directory not found!")
            
            elif choice == "3":
                if animator.video_generator:
                    input_path = input("Enter logo file path: ").strip().strip('"')
                    if input_path and os.path.exists(input_path):
                        print()
                        animator.create_ai_video(input_path)
                    else:
                        print("❌ File not found!")
                else:
                    print("🎨 Thank you for using Enhanced Logo Animator! ✨")
                    break
            
            elif choice == "4" and animator.video_generator:
                input_dir = input("Enter directory path: ").strip().strip('"')
                if input_dir and os.path.exists(input_dir):
                    print()
                    animator.batch_animate(input_dir, include_video=True)
                else:
                    print("❌ Directory not found!")
            
            elif choice == "5" and animator.video_generator:
                print("🎨 Thank you for using Enhanced Logo Animator! ✨")
                break
            
            else:
                print(f"❌ Invalid option. Please enter 1-{max_option}")
                
        except KeyboardInterrupt:
            print("\n\n🎨 Thank you for using Enhanced Logo Animator! ✨")
            break
        except Exception as e:
            print(f"❌ Error: {e}")

if __name__ == "__main__":
    main()

