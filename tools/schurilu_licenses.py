import os
import sys

from scikit_build_core.settings.skbuild_overrides import strtobool


class Licenses:
    def build_state(self, state):
        self.sdist = state == "sdist"

    def dynamic_metadata(self, settings, project):
        expression = settings["license"]
        files = ["LICENSE", "LICENSE.LGPL-2.1-only", "NOTICE"]
        pure = sys.version_info < (3, 10) or strtobool(os.getenv("SCHURILU_PURE_PYTHON", ""))
        if self.sdist or not pure:
            files.extend(["LICENSE.nanobind", "LICENSE.robin-map"])
        if not self.sdist and not pure:
            expression += " AND BSD-3-Clause"
        return {"license": expression, "license-files": files}

    def dynamic_wheel(self, settings):
        return {"license": True, "license-files": True}
