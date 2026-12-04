// Deterministic high-quality product photography matcher based on real category & title keywords

const CATEGORY_IMAGE_MAP: Record<string, string[]> = {
  "Audio & Headphones": [
    "https://images.unsplash.com/photo-1505740420928-5e560c06d30e?auto=format&fit=crop&w=800&q=80", // Headphone black
    "https://images.unsplash.com/photo-1590658268037-6bf12165a8df?auto=format&fit=crop&w=800&q=80", // Earbuds
    "https://images.unsplash.com/photo-1546435770-a3e426bf472b?auto=format&fit=crop&w=800&q=80", // Premium headphones
    "https://images.unsplash.com/photo-1608043152269-423dbba4e7e1?auto=format&fit=crop&w=800&q=80", // Bluetooth speaker
  ],
  "Laptops & Computers": [
    "https://images.unsplash.com/photo-1517336714731-489689fd1ca8?auto=format&fit=crop&w=800&q=80", // Laptop
    "https://images.unsplash.com/photo-1587829741301-dc798b83add3?auto=format&fit=crop&w=800&q=80", // Keyboard
    "https://images.unsplash.com/photo-1527864550417-7fd91fc51a46?auto=format&fit=crop&w=800&q=80", // Mouse
    "https://images.unsplash.com/photo-1527443224154-c4a3942d3acf?auto=format&fit=crop&w=800&q=80", // Monitor
  ],
  "Smartwatches & Wearables": [
    "https://images.unsplash.com/photo-1523275335684-37898b6baf30?auto=format&fit=crop&w=800&q=80", // Smart watch
    "https://images.unsplash.com/photo-1508685096489-7aacd43bd3b1?auto=format&fit=crop&w=800&q=80", // Modern watch
    "https://images.unsplash.com/photo-1579586337278-3befd40fd17a?auto=format&fit=crop&w=800&q=80", // Fitness band
  ],
  "Cameras & Photography": [
    "https://images.unsplash.com/photo-1516035069371-29a1b244cc32?auto=format&fit=crop&w=800&q=80", // Camera DSLR
    "https://images.unsplash.com/photo-1502920917128-1aa500764cbd?auto=format&fit=crop&w=800&q=80", // Camera lens
    "https://images.unsplash.com/photo-1512790182412-b19e6d62bc39?auto=format&fit=crop&w=800&q=80", // Action cam
  ],
  "Smart Home & IoT": [
    "https://images.unsplash.com/photo-1558089687-f282ffcbc126?auto=format&fit=crop&w=800&q=80", // Smart speaker
    "https://images.unsplash.com/photo-1585771724684-38269d6639fd?auto=format&fit=crop&w=800&q=80", // Smart plug / gadget
    "https://images.unsplash.com/photo-1544716278-ca5e3f4abd8c?auto=format&fit=crop&w=800&q=80", // IoT device
  ],
  "Accessories & Cables": [
    "https://images.unsplash.com/photo-1622445262464-84b14e3235b3?auto=format&fit=crop&w=800&q=80", // Charger & cable
    "https://images.unsplash.com/photo-1583863788434-e58a36330cf0?auto=format&fit=crop&w=800&q=80", // USB hub
    "https://images.unsplash.com/photo-1541689592655-f5f52825a3b8?auto=format&fit=crop&w=800&q=80", // Tech pouch / accessories
  ],
  "Gaming & Consoles": [
    "https://images.unsplash.com/photo-1600080972464-8e5f35f63d08?auto=format&fit=crop&w=800&q=80", // Controller
    "https://images.unsplash.com/photo-1592840496694-26d035b52b48?auto=format&fit=crop&w=800&q=80", // Gaming setup
    "https://images.unsplash.com/photo-1542751371-adc38448a05e?auto=format&fit=crop&w=800&q=80", // RGB keyboard
  ],
};

const DEFAULT_IMAGE = "https://images.unsplash.com/photo-1526738549149-8e07eca6c147?auto=format&fit=crop&w=800&q=80";

export function getProductImage(itemIdx: number, category?: string, title?: string): string {
  const cat = category || "Audio & Headphones";
  const titleLower = (title || "").toLowerCase();

  // Specific keyword overrides for accuracy
  if (titleLower.includes("headphone") || titleLower.includes("earbud") || titleLower.includes("earphone")) {
    return CATEGORY_IMAGE_MAP["Audio & Headphones"][itemIdx % CATEGORY_IMAGE_MAP["Audio & Headphones"].length];
  }
  if (titleLower.includes("laptop") || titleLower.includes("macbook") || titleLower.includes("notebook")) {
    return CATEGORY_IMAGE_MAP["Laptops & Computers"][0];
  }
  if (titleLower.includes("keyboard")) {
    return CATEGORY_IMAGE_MAP["Laptops & Computers"][1];
  }
  if (titleLower.includes("mouse")) {
    return CATEGORY_IMAGE_MAP["Laptops & Computers"][2];
  }
  if (titleLower.includes("monitor") || titleLower.includes("display") || titleLower.includes("screen")) {
    return CATEGORY_IMAGE_MAP["Laptops & Computers"][3];
  }
  if (titleLower.includes("watch") || titleLower.includes("fitness")) {
    return CATEGORY_IMAGE_MAP["Smartwatches & Wearables"][itemIdx % CATEGORY_IMAGE_MAP["Smartwatches & Wearables"].length];
  }
  if (titleLower.includes("camera") || titleLower.includes("lens") || titleLower.includes("tripod")) {
    return CATEGORY_IMAGE_MAP["Cameras & Photography"][itemIdx % CATEGORY_IMAGE_MAP["Cameras & Photography"].length];
  }
  if (titleLower.includes("controller") || titleLower.includes("gaming") || titleLower.includes("console")) {
    return CATEGORY_IMAGE_MAP["Gaming & Consoles"][itemIdx % CATEGORY_IMAGE_MAP["Gaming & Consoles"].length];
  }
  if (titleLower.includes("cable") || titleLower.includes("charger") || titleLower.includes("adapter") || titleLower.includes("usb")) {
    return CATEGORY_IMAGE_MAP["Accessories & Cables"][itemIdx % CATEGORY_IMAGE_MAP["Accessories & Cables"].length];
  }

  const images = CATEGORY_IMAGE_MAP[cat];
  if (!images || images.length === 0) {
    return DEFAULT_IMAGE;
  }
  return images[Math.abs(itemIdx) % images.length];
}
