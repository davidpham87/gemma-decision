(ns audit.three-tree
  "WebGL / Three.js interactive radial decision tree canvas.
   Single-click node or label to audit its split question; double-click to
   collapse/expand its subtree; drag to orbit."
  (:require ["react" :as react]
            ["three" :as THREE]
            ["three/examples/jsm/controls/OrbitControls.js" :refer [OrbitControls]]
            [applied-science.js-interop :as j]
            [audit.tree-layout :as layout]))

(defn- p-anger->color
  [p-anger]
  (let [p (max 0.0 (min 1.0 (double (or p-anger 0.5))))
        c (THREE/Color.)]
    (.setHSL c (* 0.52 (- 1.0 p)) 0.85 (+ 0.42 (* 0.14 p)))
    c))

(defn- make-node-mesh
  [node]
  (let [r (cond (zero? (:depth node)) 0.46 (:is_leaf node) 0.28 :else 0.34)
        col (p-anger->color (:p_anger node))
        em (if (or (:selected? node) (:active? node))
             (THREE/Color. "#8ab4f8") col)
        ei (cond (:selected? node) 1.05 (:active? node) 0.85 :else 0.35)
        mat (THREE/MeshStandardMaterial.
             #js {:color col :emissive em :emissiveIntensity ei
                  :roughness 0.25 :metalness 0.4})
        ^js mesh (THREE/Mesh. (THREE/SphereGeometry. r 20 16) mat)
        [x y z] (:pos node)]
    (.set (.-position mesh) x y z)
    (j/assoc! (.-userData mesh) :nodeId (:id node) :node node)
    mesh))

(defn- make-kind-ring
  [node]
  (when (not (:is_leaf node))
    (let [ch? (= "contrastive_head" (:kind node))
          geo (THREE/RingGeometry. 0.42 0.52 24)
          mat (THREE/MeshBasicMaterial.
               #js {:color (if ch? "#fdd663" "#8ab4f8")
                    :side THREE/DoubleSide :transparent true
                    :opacity (if (or (:selected? node) (:active? node))
                               0.95 0.48)})
          ^js ring (THREE/Mesh. geo mat)
          [x y z] (:pos node)]
      (.set (.-position ring) x y (+ z 0.02))
      ring)))

(defn- make-selected-ring
  [node]
  (when (:selected? node)
    (let [geo (THREE/RingGeometry. 0.62 0.78 32)
          mat (THREE/MeshBasicMaterial.
               #js {:color "#e2e2e9" :side THREE/DoubleSide
                    :transparent true :opacity 0.95})
          ^js ring (THREE/Mesh. geo mat)
          [x y z] (:pos node)]
      (.set (.-position ring) x y (+ z 0.04))
      ring)))

(defn- make-edge-object
  [edge]
  (let [pts (mapv (fn [[x y z]] (THREE/Vector3. x y z)) (:points edge))
        curve (THREE/CatmullRomCurve3. (into-array pts))]
    (if (:active? edge)
      (let [geo (THREE/TubeGeometry. curve 18 0.085 8 false)
            mat (THREE/MeshBasicMaterial. #js {:color "#8ab4f8"})]
        (THREE/Mesh. geo mat))
      (let [geo (.setFromPoints (THREE/BufferGeometry.) (.getPoints curve 14))
            mat (THREE/LineBasicMaterial.
                 #js {:color "#44474f" :transparent true :opacity 0.7})]
        (THREE/Line. geo mat)))))

(defn- make-depth-rings
  [max-r]
  (let [grp (THREE/Group.)
        n-rings (max 1 (int (js/Math.round (/ max-r 3.4))))]
    (dotimes [k n-rings]
      (let [r (* (inc k) 3.4)
            geo (THREE/RingGeometry. (- r 0.02) (+ r 0.02) 64)
            mat (THREE/MeshBasicMaterial.
                 #js {:color "#282a2f" :side THREE/DoubleSide
                      :transparent true :opacity 0.65})
            mesh (THREE/Mesh. geo mat)]
        (.add grp mesh)))
    grp))

(defn- dispose-group!
  [^js grp]
  (when grp
    (.traverse grp
               (fn [^js obj]
                 (when-let [g (.-geometry obj)] (.dispose g))
                 (when-let [m (.-material obj)] (.dispose m))))
    (.clear grp)))

(defn- populate-tree-group!
  [^js grp tree-layout]
  (dispose-group! grp)
  (.add grp (make-depth-rings (:max-radius tree-layout 6.8)))
  (doseq [edge (:edges tree-layout)]
    (.add grp (make-edge-object edge)))
  (let [pickables (array)]
    (doseq [node (:nodes tree-layout)]
      (let [m (make-node-mesh node)]
        (.add grp m)
        (.push pickables m))
      (when-let [r (make-kind-ring node)] (.add grp r))
      (when-let [s (make-selected-ring node)] (.add grp s)))
    pickables))

(defn- verdict-glyph
  [verdict]
  (case verdict
    :correct " [OK]"
    :incorrect " [X]"
    (:ambiguous :needs-revision) " [?]"
    ""))

(defn- node-label-text
  [node]
  (if (:is_leaf node)
    (str "Leaf #" (:id node) " p=" (.toFixed (double (:p_anger node 0)) 2))
    (str (or (:dimension node) (:feature node))
         " <= " (.toFixed (double (:threshold node 0)) 2))))

(defn- project-labels
  [nodes ^js camera w h selected-node-id node-verdicts]
  (when (and camera (pos? w) (pos? h))
    (into []
          (keep (fn [node]
                  (let [sel? (= (:id node) selected-node-id)]
                    (when (or (:active? node) sel? (<= (:depth node) 2))
                      (let [[x y z] (:pos node)
                            ^js v (THREE/Vector3. x y z)]
                        (.project v camera)
                        (when (<= -1.0 (.-z v) 1.0)
                          {:id (:id node) :node node
                           :left (* 0.5 (+ 1.0 (.-x v)) w)
                           :top (* 0.5 (- 1.0 (.-y v)) h)
                           :active? (:active? node) :selected? sel?
                           :verdict (get node-verdicts (:id node))
                           :label (str (node-label-text node)
                                       (verdict-glyph
                                        (get node-verdicts (:id node))))}))))))
          nodes)))

(defn- setup-renderer!
  [el]
  (let [w (max 300 (.-clientWidth el))
        h (max 240 (.-clientHeight el))
        ^js r (THREE/WebGLRenderer. #js {:antialias true :alpha true})
        ^js cam (THREE/PerspectiveCamera. 46 (/ w h) 0.1 240)
        ^js scene (THREE/Scene.)
        ^js ctrl (OrbitControls. cam (.-domElement r))
        ^js grp (THREE/Group.)]
    (.setPixelRatio r (min 2 (or js/window.devicePixelRatio 1)))
    (.setSize r w h)
    (.set (.-position cam) 0 -6.0 36)
    (j/assoc! ctrl :enableDamping true :dampingFactor 0.08)
    (.add scene (THREE/AmbientLight. "#c4c6d0" 0.9))
    (let [dl (THREE/DirectionalLight. "#ffffff" 1.1)]
      (.set (.-position dl) 8 12 18)
      (.add scene dl))
    (.add scene grp)
    (.appendChild el (.-domElement r))
    {:renderer r :camera cam :scene scene :controls ctrl :group grp}))

(defn- hit-node-at
  [ev ^js ctx pickables-ref]
  (let [^js dom (.-domElement (:renderer ctx))
        rect (.getBoundingClientRect dom)
        nx (- (* 2.0 (/ (- (.-clientX ev) (.-left rect)) (.-width rect))) 1.0)
        ny (- 1.0 (* 2.0 (/ (- (.-clientY ev) (.-top rect)) (.-height rect))))
        rc (THREE/Raycaster.)]
    (.setFromCamera rc (THREE/Vector2. nx ny) (:camera ctx))
    (let [hits (.intersectObjects rc (or (j/get pickables-ref :current) #js [])
                                  false)]
      (when (pos? (alength hits))
        (let [^js obj (.-object (aget hits 0))]
          (j/get (.-userData obj) :node))))))

(defn- handle-canvas-click!
  [ev ^js ctx pickables-ref drag-ref on-select-node]
  (let [dp (j/get drag-ref :current)
        dx (if dp (- (.-clientX ev) (:x dp)) 0)
        dy (if dp (- (.-clientY ev) (:y dp)) 0)]
    (when (< (+ (* dx dx) (* dy dy)) 25)
      (when-let [node (hit-node-at ev ctx pickables-ref)]
        (when on-select-node (on-select-node node))))))

(defn- handle-canvas-dblclick!
  [ev ^js ctx pickables-ref on-toggle-collapse]
  (when-let [node (hit-node-at ev ctx pickables-ref)]
    (when (and on-toggle-collapse (:has-children? node))
      (on-toggle-collapse (:id node)))))

(defn- attach-resize-observer
  [el ctx]
  (let [^js cam (:camera ctx)
        ^js ren (:renderer ctx)
        ro (js/ResizeObserver.
            (fn []
              (let [w (max 300 (.-clientWidth el))
                    h (max 240 (.-clientHeight el))]
                (j/assoc! cam :aspect (/ w h))
                (.updateProjectionMatrix cam)
                (.setSize ren w h))))]
    (.observe ro el)
    ro))

(defn- start-render-loop!
  [el ctx meta-ref last-labels-ref set-labels! raf]
  (letfn [(tick []
            (.update (:controls ctx))
            (.render (:renderer ctx) (:scene ctx) (:camera ctx))
            (let [{:keys [tl selected-id verdicts]} (j/get meta-ref :current)
                  next-lbls (project-labels (:nodes tl) (:camera ctx)
                                            (.-clientWidth el)
                                            (.-clientHeight el)
                                            selected-id verdicts)]
              (when (not= next-lbls (j/get last-labels-ref :current))
                (j/assoc! last-labels-ref :current next-lbls)
                (set-labels! next-lbls)))
            (reset! raf (js/requestAnimationFrame tick)))]
    (tick)))

(defn- use-three-lifecycle!
  [mount-ref ctx-ref meta-ref last-labels-ref set-labels!]
  (react/useEffect
   (fn []
     (if-let [el (.-current mount-ref)]
       (let [ctx (setup-renderer! el)
             raf (atom nil)
             ro (attach-resize-observer el ctx)]
         (j/assoc! ctx-ref :current ctx)
         (start-render-loop! el ctx meta-ref last-labels-ref set-labels! raf)
         (fn []
           (when @raf (js/cancelAnimationFrame @raf))
           (.disconnect ro)
           (.dispose (:controls ctx))
           (dispose-group! (:group ctx))
           (.dispose (:renderer ctx))
           (.remove (.-domElement (:renderer ctx)))
           (j/assoc! ctx-ref :current nil)))
       js/undefined))
   #js []))

(defn- label-classes
  [active? selected? verdict]
  (str (when active? "active-path ")
       (when selected? "selected-node ")
       (case verdict
         :correct "label-verdict-ok"
         :incorrect "label-verdict-bad"
         (:ambiguous :needs-revision) "label-verdict-amb"
         "")))

(defn- tree-overlay-labels
  [labels on-select-node]
  (into [:div.tree-label-layer]
        (map (fn [{:keys [id node left top active? selected? verdict label]}]
               ^{:key id}
               [:button.tree-node-label
                {:type "button"
                 :class (label-classes active? selected? verdict)
                 :aria-pressed (boolean selected?)
                 :style {:left (str left "px") :top (str top "px")}
                 :on-click #(do (.stopPropagation %)
                                (when on-select-node (on-select-node node)))}
                label])
             labels)))

(defn- three-tree-stage
  [mount-ref ctx-ref pickables-ref drag-ref labels
   on-toggle-collapse on-select-node]
  [:div.stage-viewport
   {:on-pointer-down #(j/assoc! drag-ref :current
                                {:x (.-clientX %) :y (.-clientY %)})
    :on-click #(when-let [c (j/get ctx-ref :current)]
                 (handle-canvas-click! % c pickables-ref drag-ref
                                       on-select-node))
    :on-double-click #(when-let [c (j/get ctx-ref :current)]
                        (handle-canvas-dblclick! % c pickables-ref
                                                 on-toggle-collapse))}
   [:div.canvas-mount {:ref mount-ref}]
   [tree-overlay-labels labels on-select-node]
   [:div.stage-hud
    [:span.hud-pill
     (str "Three.js WebGL · Click node/label to audit · "
          "Double-click to collapse · Drag=Orbit")]]])

(defn- mark-selected-node
  [tl selected-node-id]
  (update tl :nodes
          (fn [nodes]
            (mapv #(assoc % :selected? (= (:id %) selected-node-id)) nodes))))

(defn- use-tree-layout
  [tree-data collapsed-ids active-path-ids selected-node-id]
  (react/useMemo
   #(-> (layout/layout-radial-tree
         tree-data {:collapsed-ids collapsed-ids
                    :active-path-ids active-path-ids})
        (mark-selected-node selected-node-id))
   #js [tree-data collapsed-ids active-path-ids selected-node-id]))

(defn- three-tree-inner
  [{:keys [tree-data active-path-ids collapsed-ids selected-node-id
           node-verdicts on-toggle-collapse on-select-node]}]
  (let [mount-ref (react/useRef nil) ctx-ref (react/useRef nil)
        pickables-ref (react/useRef #js []) meta-ref (react/useRef {})
        drag-ref (react/useRef nil) last-labels-ref (react/useRef nil)
        [labels set-labels!] (react/useState [])
        tl (use-tree-layout tree-data collapsed-ids active-path-ids
                            selected-node-id)]
    (j/assoc! meta-ref :current
              {:tl tl :selected-id selected-node-id :verdicts node-verdicts})
    (use-three-lifecycle! mount-ref ctx-ref meta-ref last-labels-ref set-labels!)
    (react/useEffect
     #(do (when-let [c (j/get ctx-ref :current)]
            (j/assoc! pickables-ref :current (populate-tree-group! (:group c) tl)))
          js/undefined) #js [tl])
    [three-tree-stage mount-ref ctx-ref pickables-ref drag-ref labels
     on-toggle-collapse on-select-node]))

(defn radial-tree-view
  "Mounts interactive Three.js radial decision tree canvas."
  [props]
  [:f> three-tree-inner props])
