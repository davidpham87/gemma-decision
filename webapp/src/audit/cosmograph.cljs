(ns audit.cosmograph
  "Pure CLJS Cosmograph & @cosmograph/cosmos spec compiler, point-coloring,
   coordinate projection, and invariant verifier. Zero DOM or Three.js imports."
  (:require [audit.state :as st]
            [clojure.string :as str]))

(def default-space-size
  "Canonical cosmos.gl world coordinate span [0, 4096]."
  4096.0)

(def status-hex-colors
  "Semantic hex palette for GoEmotions audit point states (Google Material)."
  {:tp "#81c995"
   :tn "#9aa0a6"
   :fp "#fdd663"
   :fn "#f28b82"
   :flipped-gain "#8ab4f8"
   :flipped-loss "#fde293"
   :continuous-loss "#ea4335"
   :continuous-fn "#c58af9"})

(defn clamp-num
  "Clamps numeric value v to [lo, hi]."
  [v lo hi]
  (max (double lo) (min (double hi) (double v))))

(defn hex->rgba-unit
  "Converts '#rrggbb' hex string and alpha [0..1] to normalized [r g b a]."
  [hex alpha]
  (let [s (str/replace (or hex "#64748b") #"^#" "")
        r (/ (js/parseInt (subs s 0 2) 16) 255.0)
        g (/ (js/parseInt (subs s 2 4) 16) 255.0)
        b (/ (js/parseInt (subs s 4 6) 16) 255.0)
        a (clamp-num (or alpha 1.0) 0.0 1.0)]
    [(if (js/Number.isNaN r) 0.39 r)
     (if (js/Number.isNaN g) 0.45 g)
     (if (js/Number.isNaN b) 0.55 b)
     a]))

(defn scale-coord
  "Maps centered [-bound, +bound] coordinate into [0, spaceSize] world units."
  [v center half-span coord-bound]
  (let [b (max 1e-6 (double coord-bound))
        norm (clamp-num (/ (double v) b) -1.25 1.25)]
    (+ center (* half-span norm))))

(defn project-coords-2d
  "Projects audit points [x y z] into [0, space-sz] 2D coords."
  [points space-sz coord-bound]
  (let [s (double (or space-sz default-space-size))
        c (* 0.5 s)
        hs (* 0.36 s)]
    (mapv (fn [pt]
            [(scale-coord (:x pt 0.0) c hs coord-bound)
             (scale-coord (:y pt 0.0) c hs coord-bound)])
          points)))

(defn project-coords-3d
  "Projects audit points [x y z] into [0, space-sz]^3 3D coords."
  [points space-sz coord-bound]
  (let [s (double (or space-sz default-space-size))
        c (* 0.5 s)
        hs (* 0.36 s)]
    (mapv (fn [pt]
            [(scale-coord (:x pt 0.0) c hs coord-bound)
             (scale-coord (:y pt 0.0) c hs coord-bound)
             (scale-coord (:z pt 0.0) c hs coord-bound)])
          points)))

(defn- prob->hex
  [p]
  (let [v (clamp-num (or p 0.0) 0.0 1.0)]
    (cond
      (>= v 0.75) "#e11d48"
      (>= v 0.50) "#f59e0b"
      (>= v 0.25) "#22d3ee"
      :else "#475569")))

(defn- hex-alpha-for-mode
  [status flip closs? flipped? prob color-mode]
  (case color-mode
    :prob [(prob->hex prob) (+ 0.42 (* 0.58 (clamp-num (or prob 0.0) 0.0 1.0)))]
    :continuous-loss
    (cond closs? [(:continuous-fn status-hex-colors) 1.0]
          (= status :tp) [(:tp status-hex-colors) 0.55]
          :else [(:tn status-hex-colors) 0.22])
    :flips
    (cond (#{:fp->tn :fn->tp} flip) [(:flipped-gain status-hex-colors) 1.0]
          (#{:tp->fn :tn->fp} flip) [(:flipped-loss status-hex-colors) 1.0]
          flipped? [(:flipped-gain status-hex-colors) 0.72]
          closs? [(:continuous-loss status-hex-colors) 0.85]
          :else [(:tn status-hex-colors) 0.28])
    (cond closs? [(:continuous-loss status-hex-colors) 0.96]
          (#{:fp->tn :fn->tp} flip) [(:flipped-gain status-hex-colors) 0.98]
          :else [(get status-hex-colors status "#64748b")
                 (if (= status :tn) 0.52 0.92)])))

(defn point-color-rgba
  "Determines normalized [r g b a] for an audit point given color-mode."
  [pt iter-idx color-mode]
  (let [status (st/point-status-at pt iter-idx)
        flip (st/point-flip-at pt iter-idx)
        prob (nth (:probs_by_iter pt) iter-idx 0.0)
        [hex alpha] (hex-alpha-for-mode status flip (boolean (:continuous_loss pt))
                                        (boolean (:ever_flipped pt)) prob color-mode)]
    (hex->rgba-unit hex alpha)))

(defn point-size-value
  "Computes visual radius for an audit point."
  [pt iter-idx selected-id]
  (let [status (st/point-status-at pt iter-idx)
        closs? (boolean (:continuous_loss pt))]
    (cond
      (= (:id pt) selected-id) 13.5
      closs? 8.5
      (not= status :tn) 6.2
      :else 3.6)))

(defn filter-links
  "Filters [u v cos] links to valid indices within [0, n-nodes-1]."
  [links n-nodes min-cos]
  (let [cut (double (or min-cos 0.55))]
    (filterv (fn [[u v w]]
               (and (integer? u) (integer? v)
                    (<= 0 u (dec n-nodes)) (<= 0 v (dec n-nodes))
                    (not= u v)
                    (>= (double w) cut)))
             links)))

(defn- base-render-config
  [dim3? point-size-scale]
  (let [ps (clamp-num (or point-size-scale (if dim3? 2.1 1.4)) 0.4 5.0)]
    {:spaceDimensions (if dim3? 3 2)
     :backgroundColor "#0c0e13"
     :pointSizeScale ps
     :pointOpacity 0.92
     :pointGreyoutOpacity 0.15
     :pointSphereShading dim3?
     :pointDepthFade (if dim3? 0.35 0.0)
     :cameraFov 45.0
     :renderHoveredPointRing true
     :hoveredPointRingColor "#e2e2e9"
     :focusedPointRingColor "#abc7ff"}))

(defn- sim-and-link-config
  [{:keys [sim-running? render-links? curved-links? link-opacity
           repulsion gravity link-spring]}]
  {:enableSimulation (boolean sim-running?)
   :enableDrag true :enableZoom true :scalePointsOnZoom true
   :fitViewOnInit true :fitViewDelay 120 :fitViewPadding 0.14
   :renderLinks (if (nil? render-links?) true (boolean render-links?))
   :curvedLinks (boolean curved-links?)
   :curvedLinkSegments 15 :curvedLinkWeight 0.8 :curvedLinkControlPointDistance 0.45
   :linkDefaultWidth 0.9
   :linkOpacity (clamp-num (or link-opacity 0.25) 0.0 1.0)
   :linkColorInterpolateFromEndpoints true
   :simulationRepulsion (clamp-num (or repulsion 0.9) 0.1 3.0)
   :simulationGravity (clamp-num (or gravity 0.15) 0.0 1.0)
   :simulationLinkSpring (clamp-num (or link-spring 0.8) 0.1 2.5)
   :simulationFriction 0.85 :rescalePositions false :randomSeed 42})

(defn compile-cosmos-config
  "Compiles pure @cosmograph/cosmos GraphConfigInterface map."
  [{:keys [space-mode point-size-scale]
    :or {space-mode :3d}
    :as opts}]
  (merge (base-render-config (= space-mode :3d) point-size-scale)
         (sim-and-link-config opts)))

(defn build-cosmos-spec
  "Compiles full Cosmograph coordinates, colors, sizes, links, and config."
  [data {:keys [iter-idx color-mode selected-id space-mode
                coord-bound min-cos]
         :or {iter-idx 0 color-mode :status space-mode :3d
              coord-bound 1200.0 min-cos 0.55}
         :as opts}]
  (let [pts (vec (:audit_points data))
        n (count pts)
        coords (if (= space-mode :3d)
                 (project-coords-3d pts default-space-size coord-bound)
                 (project-coords-2d pts default-space-size coord-bound))]
    {:config (compile-cosmos-config (assoc opts :space-mode space-mode))
     :n-nodes n :dimensions (if (= space-mode :3d) 3 2) :coords coords
     :colors (mapv #(point-color-rgba % iter-idx color-mode) pts)
     :sizes (mapv #(point-size-value % iter-idx selected-id) pts)
     :links (filter-links (:graph_links data) n min-cos)}))

(defn check-cosmograph-invariants
  "Verifies coordinates, RGBA bounds, sizes, and link validity."
  [{:keys [config coords colors sizes links n-nodes]}]
  {:n-nodes n-nodes
   :n-links (count links)
   :space-dimensions (:spaceDimensions config)
   :coords-in-space? (every? (fn [pt]
                               (every? #(<= -512.0 (double %) 4608.0) pt))
                             coords)
   :rgba-in-unit-range? (every? (fn [rgba]
                                  (and (= 4 (count rgba))
                                       (every? #(<= 0.0 (double %) 1.0) rgba)))
                                colors)
   :sizes-positive? (every? #(pos? (double %)) sizes)
   :links-valid? (every? (fn [[u v w]]
                           (and (<= 0 u (dec n-nodes))
                                (<= 0 v (dec n-nodes))
                                (<= -1.0 (double w) 1.0)))
                         links)})
