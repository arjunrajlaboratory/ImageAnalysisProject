FROM nimbusimage/worker-base:latest

# numpy, scipy, shapely (>= 2.1, for coverage_simplify) and
# annotation_utilities come from the base image. rasterio traces region
# outlines along the map's grid cells (hotspot.masks_to_polygons).
SHELL ["conda", "run", "-n", "worker", "/bin/bash", "-c"]
RUN pip install --no-cache-dir "rasterio>=1.4" && \
    python -c "import rasterio.features, shapely; shapely.coverage_simplify"

COPY ./workers/annotations/hotspot_regions/entrypoint.py /
COPY ./workers/annotations/hotspot_regions/hotspot.py /

LABEL isUPennContrastWorker="" \
      isGPUWorker="false" \
      isAnnotationWorker="" \
      annotationShape="polygon" \
      interfaceName="Hotspot Regions" \
      interfaceCategory="Spatial analysis" \
      description="Draws regions where cells share a quality (smoothed property or density) or lie near tagged cells, and links every cell inside" \
      advancedOptionsPanel="False" \
      annotationConfigurationPanel="False" \
      defaultToolName="Hotspot Regions"

# ENTRYPOINT inherited from worker-base (run_worker.sh /entrypoint.py)
