from .krea2_regional import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
from .krea2_builder import (BUILDER_NODE_CLASS_MAPPINGS,
                            BUILDER_NODE_DISPLAY_NAME_MAPPINGS)
from .krea2_latent import (LATENT_NODE_CLASS_MAPPINGS,
                           LATENT_NODE_DISPLAY_NAME_MAPPINGS)
from .ideogram_bridge import (BRIDGE_NODE_CLASS_MAPPINGS,
                              BRIDGE_NODE_DISPLAY_NAME_MAPPINGS)
from .krea2_detailer import (DETAILER_NODE_CLASS_MAPPINGS,
                             DETAILER_NODE_DISPLAY_NAME_MAPPINGS)

NODE_CLASS_MAPPINGS = {**NODE_CLASS_MAPPINGS,
                       **BUILDER_NODE_CLASS_MAPPINGS,
                       **LATENT_NODE_CLASS_MAPPINGS,
                       **BRIDGE_NODE_CLASS_MAPPINGS,
                       **DETAILER_NODE_CLASS_MAPPINGS}
NODE_DISPLAY_NAME_MAPPINGS = {**NODE_DISPLAY_NAME_MAPPINGS,
                              **BUILDER_NODE_DISPLAY_NAME_MAPPINGS,
                              **LATENT_NODE_DISPLAY_NAME_MAPPINGS,
                              **BRIDGE_NODE_DISPLAY_NAME_MAPPINGS,
                              **DETAILER_NODE_DISPLAY_NAME_MAPPINGS}

# FLOYO: server_routes is not imported, so this pack adds no HTTP route. The
# route served the LoRA info panel, and our editor servers hold empty files in
# place of the LoRAs, so it could only answer "no tags".

WEB_DIRECTORY = "./web/js"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS",
           "WEB_DIRECTORY"]
