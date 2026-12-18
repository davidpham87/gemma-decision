(ns audit.three-tree
  "WebGL / Three.js interactive radial decision tree canvas.
   Uses THREE.WebGLRenderer, OrbitControls, glowing node spheres/rings,
   active-path tubes, raycasting click, and 2D projected HTML overlay labels."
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
  (let [r (cond (zero? (:depth node)) 0.46
                (:is_leaf node) 0.28
                :else 0.34)
        geo (THREE/SphereGeometry. r 20 16)
        col (p-anger->color (:p_anger node))
        em (if (:active? node) (THREE/Color. "#22d3ee") col)
        mat (THREE/MeshStandardMaterial.
             #js {:color col :emissive em
                  :emissiveIntensity (if (:active? node) 0.95 0.38)
                  :roughness 0.25 :metalness 0.4})
        ^js mesh (THREE/Mesh. geo mat)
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
               #js {:color (if ch? "#f59e0b" "#22d3ee")
                    :side THREE/DoubleSide :transparent true
                    :opacity (if (:active? node) 0.95 0.45)})
          ^js ring (THREE/Mesh. geo mat)
          [x y z] (:pos node)]
      (.set (.-position ring) x y (+ z 0.02))
      ring)))

(defn- make-edge-object
  [edge]
  (let [pts (mapv (fn [[x y z]] (THREE/Vector3. x y z)) (:points edge))
        curve (THREE/CatmullRomCurve3. (into-array pts))]
    (if (:active? edge)
      (let [geo (THREE/TubeGeometry. curve 18 0.085 8 false)
            mat (THREE/MeshBasicMaterial. #js {:color "#22d3ee"})]
        (THREE/Mesh. geo mat))
      (let [geo (.setFromPoints (THREE/BufferGeometry.) (.getPoints curve 14))
            mat (THREE/LineBasicMaterial.
                 #js {:color "#334155" :transparent true :opacity 0.65})]
        (THREE/Line. geo mat)))))

(defn- make-depth-rings
  [max-r]
  (let [grp (THREE/Group.)
        n-rings (max 1 (int (js/Math.round (/ max-r 3.4))))]
    (dotimes [k n-rings]
      (let [r (* (inc k) 3.4)
            geo (THREE/RingGeometry. (- r 0.02) (+ r 0.02) 64)
            mat (THREE/MeshBasicMaterial.
                 #js {:color "#1e293b" :side THREE/DoubleSide
                      :transparent true :opacity 0.55})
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
      (when-let [r (make-kind-ring node)]
        (.add grp r)))
    pickables))

(defn- project-labels
  [nodes ^js camera w h]
  (when (and camera (pos? w) (pos? h))
    (into []
          (keep (fn [node]
                  (when (or (:active? node) (<= (:depth node) 2))
                    (let [[x y z] (:pos node)
                          ^js v (THREE/Vector3. x y z)]
                      (.project v camera)
                      (when (<= -1.0 (.-z v) 1.0)
                        {:id (:id node)
                         :left (* 0.5 (+ 1.0 (.-x v)) w)
                         :top (* 0.5 (- 1.0 (.-y v)) h)
                         :active? (:active? node)
                         :label (if (:is_leaf node)
                                  (str "p=" (.toFixed (double (:p_anger node 0)) 2))
                                  (str (or (:dimension node) (:feature node))
                                       " <= "
                                       (.toFixed (double (:threshold node 0)) 2)))})))))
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
    (.add scene (THREE/AmbientLight. "#cbd5e1" 0.9))
    (let [dl (THREE/DirectionalLight. "#ffffff" 1.1)]
      (.set (.-position dl) 8 12 18)
      (.add scene dl))
    (.add scene grp)
    (.appendChild el (.-domElement r))
    {:renderer r :camera cam :scene scene :controls ctrl :group grp}))

(defn- handle-canvas-click!
  [ev ^js ctx pickables-ref on-toggle-collapse on-select-node]
  (let [^js dom (.-domElement (:renderer ctx))
        rect (.getBoundingClientRect dom)
        nx (- (* 2.0 (/ (- (.-clientX ev) (.-left rect)) (.-width rect))) 1.0)
        ny (- 1.0 (* 2.0 (/ (- (.-clientY ev) (.-top rect)) (.-height rect))))
        rc (THREE/Raycaster.)]
    (.setFromCamera rc (THREE/Vector2. nx ny) (:camera ctx))
    (let [hits (.intersectObjects rc (or (j/get pickables-ref :current) #js [])
                                  false)]
      (when (pos? (alength hits))
        (let [^js node-obj (.-object (aget hits 0))
              nid (j/get (.-userData node-obj) :nodeId)
              node (j/get (.-userData node-obj) :node)]
          (when on-select-node (on-select-node node))
          (when (and on-toggle-collapse (:has-children? node))
            (on-toggle-collapse nid)))))))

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
  [el ctx layout-ref last-labels-ref set-labels! raf]
  (letfn [(tick []
            (.update (:controls ctx))
            (.render (:renderer ctx) (:scene ctx) (:camera ctx))
            (let [next-lbls (project-labels (:nodes (j/get layout-ref :current))
                                            (:camera ctx)
                                            (.-clientWidth el)
                                            (.-clientHeight el))]
              (when (not= next-lbls (j/get last-labels-ref :current))
                (j/assoc! last-labels-ref :current next-lbls)
                (set-labels! next-lbls)))
            (reset! raf (js/requestAnimationFrame tick)))]
    (tick)))

(defn- use-three-lifecycle!
  [mount-ref ctx-ref layout-ref last-labels-ref set-labels!]
  (react/useEffect
   (fn []
     (if-let [el (.-current mount-ref)]
       (let [ctx (setup-renderer! el)
             raf (atom nil)
             ro (attach-resize-observer el ctx)]
         (j/assoc! ctx-ref :current ctx)
         (start-render-loop! el ctx layout-ref last-labels-ref set-labels! raf)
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

(defn- tree-overlay-labels
  [labels]
  (into [:div.tree-label-layer]
        (map (fn [{:keys [id left top active? label]}]
               ^{:key id}
               [:span.tree-node-label
                {:class (when active? "active-path")
                 :style {:left (str left "px") :top (str top "px")}}
                label])
             labels)))

(defn- three-tree-stage
  [mount-ref ctx-ref pickables-ref labels on-toggle-collapse on-select-node]
  [:div.stage-viewport
   {:on-click #(when-let [c (j/get ctx-ref :current)]
                 (handle-canvas-click! % c pickables-ref
                                       on-toggle-collapse on-select-node))}
   [:div.canvas-mount {:ref mount-ref}]
   [tree-overlay-labels labels]
   [:div.stage-hud
    [:span.hud-pill
     "Three.js WebGL · Radial Tree · Click node to collapse · Drag=Orbit"]]])

(defn- three-tree-inner
  [{:keys [tree-data active-path-ids collapsed-ids
           on-toggle-collapse on-select-node]}]
  (let [mount-ref (react/useRef nil) ctx-ref (react/useRef nil)
        pickables-ref (react/useRef #js []) layout-ref (react/useRef {})
        last-labels-ref (react/useRef nil) [labels set-labels!] (react/useState [])
        tl (react/useMemo #(layout/layout-radial-tree
                            tree-data {:collapsed-ids collapsed-ids
                                       :active-path-ids active-path-ids})
                          #js [tree-data collapsed-ids active-path-ids])]
    (j/assoc! layout-ref :current tl)
    (use-three-lifecycle! mount-ref ctx-ref layout-ref last-labels-ref set-labels!)
    (react/useEffect
     #(do (when-let [c (j/get ctx-ref :current)]
            (j/assoc! pickables-ref :current (populate-tree-group! (:group c) tl)))
          js/undefined)
     #js [tl])
    [three-tree-stage mount-ref ctx-ref pickables-ref labels
     on-toggle-collapse on-select-node]))

(defn radial-tree-view
  "Mounts interactive Three.js radial decision tree canvas."
  [props]
  [:f> three-tree-inner props])
