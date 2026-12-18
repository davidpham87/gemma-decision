(ns audit.cosmos-view
  "WebGL2 @cosmograph/cosmos interactive GPU scatter/graph view.
   Clicking any point selects it for per-input audit & updates the radial tree."
  (:require ["@cosmograph/cosmos" :refer [Graph]]
            ["react" :as react]
            [applied-science.js-interop :as j]
            [audit.cosmograph :as cosmos]))

(defn- fill-positions
  [coords dim]
  (let [n (count coords)
        arr (js/Float32Array. (* n dim))]
    (dotimes [i n]
      (let [pt (nth coords i)
            b (* i dim)]
        (dotimes [d dim]
          (aset arr (+ b d) (double (nth pt d 0.0))))))
    arr))

(defn- fill-colors
  [colors]
  (let [n (count colors)
        arr (js/Float32Array. (* n 4))]
    (dotimes [i n]
      (let [[r g b a] (nth colors i)
            cb (* i 4)]
        (aset arr cb r)
        (aset arr (+ cb 1) g)
        (aset arr (+ cb 2) b)
        (aset arr (+ cb 3) a)))
    arr))

(defn- fill-sizes
  [sizes]
  (let [n (count sizes)
        arr (js/Float32Array. n)]
    (dotimes [i n]
      (aset arr i (double (nth sizes i 4.0))))
    arr))

(defn- fill-links
  [links]
  (let [m (count links)
        arr (js/Float32Array. (* m 2))]
    (dotimes [i m]
      (let [[u v _] (nth links i)
            b (* i 2)]
        (aset arr b u)
        (aset arr (+ b 1) v)))
    arr))

(defn- make-init-config
  [spec on-select-idx]
  (let [cfg (clj->js (:config spec))]
    (j/assoc! cfg
              "onPointClick" (fn [idx] (when (some? idx) (on-select-idx idx)))
              "onBackgroundClick" (fn [] nil))
    cfg))

(defn- render-if-paused!
  [^js g sim-ref]
  (when-not (j/get sim-ref :current)
    (.render g 0.0 0)))

(defn- sync-geometry!
  [^js g coords dim sim-ref]
  (when (and g (pos? (count coords)))
    (.setPointPositions g (fill-positions coords dim)
                        #js {"dimensions" dim "dontRescale" true})
    (render-if-paused! g sim-ref)
    (.fitView g 180 0.14)))

(defn- sync-links!
  [^js g links sim-ref]
  (when g
    (.setLinks g (fill-links links))
    (render-if-paused! g sim-ref)))

(defn- sync-appearance!
  [^js g colors sizes sel-idx sim-ref]
  (when (and g (pos? (count colors)))
    (.setPointColors g (fill-colors colors))
    (.setPointSizes g (fill-sizes sizes))
    (.setConfigPartial g #js {"focusedPointIndex"
                              (if (some? sel-idx) sel-idx js/undefined)})
    (render-if-paused! g sim-ref)))

(defn- cosmos-legend
  [color-mode]
  (if (= color-mode :prob)
    [:div.legend-row
     [:span.legend-item [:span.legend-dot {:style {:background "#475569"}}] "<0.25"]
     [:span.legend-item [:span.legend-dot {:style {:background "#22d3ee"}}] "0.25-0.5"]
     [:span.legend-item [:span.legend-dot {:style {:background "#f59e0b"}}] "0.5-0.75"]
     [:span.legend-item [:span.legend-dot {:style {:background "#e11d48"}}] ">=0.75"]]
    [:div.legend-row
     [:span.legend-item [:span.legend-dot {:style {:background "#10b981"}}] "TP"]
     [:span.legend-item [:span.legend-dot {:style {:background "#64748b"}}] "TN"]
     [:span.legend-item [:span.legend-dot {:style {:background "#f59e0b"}}] "FP"]
     [:span.legend-item [:span.legend-dot {:style {:background "#f43f5e"}}] "FN"]
     [:span.legend-item [:span.legend-dot {:style {:background "#22d3ee"}}] "Flipped"]
     [:span.legend-item [:span.legend-dot {:style {:background "#e11d48"}}] "Unflippable"]]))

(defn- slider-ctrl
  [label val lo hi step on-change]
  [:label.cosmos-slider
   [:span.cosmos-slider-lbl (str label " " (.toFixed (double val) 2))]
   [:input {:type "range" :min lo :max hi :step step :value val
            :aria-label label
            :on-change #(on-change (js/parseFloat (.. % -target -value)))}]])

(defn- cosmos-btn-row
  [{:keys [sim-running? render-links? curved-links?]} on-update-opts on-fit-view]
  [:div.cosmos-btn-row
   [:button.btn {:class (when sim-running? "btn-active")
                 :aria-pressed (boolean sim-running?)
                 :on-click #(on-update-opts :sim-running? (not sim-running?))}
    (if sim-running? "Pause Sim" "Run Sim")]
   [:button.btn {:class (when render-links? "btn-active")
                 :aria-pressed (boolean render-links?)
                 :on-click #(on-update-opts :render-links? (not render-links?))}
    (if render-links? "Links: On" "Links: Off")]
   [:button.btn {:class (when curved-links? "btn-active")
                 :aria-pressed (boolean curved-links?)
                 :on-click #(on-update-opts :curved-links? (not curved-links?))}
    "Curved"]
   [:button.btn {:on-click on-fit-view} "Fit View"]])

(defn- cosmos-sliders-grid
  [{:keys [point-size-scale link-opacity min-cos repulsion link-spring gravity]}
   on-update-opts]
  [:div.cosmos-sliders-grid
   [slider-ctrl "Pt Size" point-size-scale 0.5 4.0 0.1 #(on-update-opts :point-size-scale %)]
   [slider-ctrl "Link α" link-opacity 0.0 1.0 0.05 #(on-update-opts :link-opacity %)]
   [slider-ctrl "Min Cos" min-cos 0.55 0.96 0.01 #(on-update-opts :min-cos %)]
   [slider-ctrl "Repulse" repulsion 0.2 3.0 0.1 #(on-update-opts :repulsion %)]
   [slider-ctrl "Spring" link-spring 0.1 2.0 0.1 #(on-update-opts :link-spring %)]
   [slider-ctrl "Gravity" gravity 0.0 1.0 0.05 #(on-update-opts :gravity %)]])

(defn- cosmos-controls-bar
  [{:keys [cosmos-opts on-update-opts on-fit-view]}]
  [:div.cosmos-controls
   [cosmos-btn-row cosmos-opts on-update-opts on-fit-view]
   [cosmos-sliders-grid cosmos-opts on-update-opts]])

(defn- attach-resize-observer!
  [el graph-ref sim-ref]
  (let [ro (js/ResizeObserver.
            (fn []
              (when-let [^js g (j/get graph-ref :current)]
                (render-if-paused! g sim-ref))))]
    (.observe ro el)
    ro))

(defn- use-cosmos-mount!
  [mount-ref graph-ref pts-ref sim-ref init-cfg on-select-point]
  (react/useEffect
   (fn []
     (if-let [el (.-current mount-ref)]
       (let [on-click #(when-let [pt (nth (j/get pts-ref :current) % nil)]
                         (on-select-point (:id pt)))
             ^js g (Graph. el (make-init-config {:config init-cfg} on-click))
             ro (attach-resize-observer! el graph-ref sim-ref)]
         (j/assoc! graph-ref :current g)
         (some-> (j/get g :ready) (.catch (fn [_] nil)))
         #(do (.disconnect ro) (.destroy g) (j/assoc! graph-ref :current nil)))
       js/undefined))
   #js []))

(defn- use-cosmos-geometry!
  [graph-ref sim-ref data space-mode min-cos]
  (let [pts (vec (:audit_points data))
        dim (if (= space-mode :3d) 3 2)
        coords (react/useMemo
                #(if (= space-mode :3d)
                   (cosmos/project-coords-3d pts cosmos/default-space-size 1200.0)
                   (cosmos/project-coords-2d pts cosmos/default-space-size 1200.0))
                #js [data space-mode])
        links (react/useMemo
               #(cosmos/filter-links (:graph_links data) (count pts) min-cos)
               #js [data min-cos])]
    (react/useEffect
     #(do (sync-geometry! (j/get graph-ref :current) coords dim sim-ref) js/undefined)
     #js [coords dim])
    (react/useEffect
     #(do (sync-links! (j/get graph-ref :current) links sim-ref) js/undefined)
     #js [links])
    {:n-nodes (count pts) :n-links (count links)}))

(defn- use-cosmos-sim!
  [graph-ref sim-running?]
  (react/useEffect
   #(do (when-let [^js g (j/get graph-ref :current)]
          (if sim-running? (.start g 1.0) (.pause g)))
        js/undefined)
   #js [sim-running?]))

(defn- use-cosmos-visuals!
  [graph-ref sim-ref data iter-idx color-mode selected-id sel-idx cfg]
  (let [pts (vec (:audit_points data))
        colors (react/useMemo #(mapv (fn [p] (cosmos/point-color-rgba p iter-idx color-mode)) pts)
                              #js [data iter-idx color-mode])
        sizes (react/useMemo #(mapv (fn [p] (cosmos/point-size-value p iter-idx selected-id)) pts)
                             #js [data iter-idx selected-id])]
    (react/useEffect
     #(do (when-let [^js g (j/get graph-ref :current)]
            (.setConfigPartial g (clj->js cfg))
            (render-if-paused! g sim-ref))
          js/undefined)
     #js [cfg])
    (react/useEffect
     #(do (sync-appearance! (j/get graph-ref :current) colors sizes sel-idx sim-ref) js/undefined)
     #js [colors sizes sel-idx])))

(defn- cosmos-viewport
  [mount-ref n-nodes n-links color-mode]
  [:div.stage-viewport
   [:div.canvas-mount {:ref mount-ref}]
   [:div.stage-hud
    [:span.hud-pill
     (str "@cosmograph/cosmos · " n-nodes " pts · " n-links " k-NN links")]
    [:div.hud-pill [cosmos-legend color-mode]]]])

(defn- cosmos-stage-inner
  [{:keys [data iter-idx color-mode selected-id space-mode cosmos-opts
           on-update-opts on-select-point]}]
  (let [mount-ref (react/useRef nil) graph-ref (react/useRef nil)
        pts (:audit_points data) pts-ref (react/useRef pts)
        sim-running? (boolean (:sim-running? cosmos-opts))
        sim-ref (react/useRef sim-running?)
        sel-idx (first (keep-indexed #(when (= (:id %2) selected-id) %1) pts))
        cfg (react/useMemo #(cosmos/compile-cosmos-config (assoc cosmos-opts :space-mode space-mode))
                           #js [cosmos-opts space-mode])
        fit-fn #(when-let [^js g (j/get graph-ref :current)] (.fitView g 220 0.14))]
    (j/assoc! pts-ref :current pts)
    (j/assoc! sim-ref :current sim-running?)
    (use-cosmos-mount! mount-ref graph-ref pts-ref sim-ref cfg on-select-point)
    (let [{:keys [n-nodes n-links]} (use-cosmos-geometry! graph-ref sim-ref data space-mode (:min-cos cosmos-opts))]
      (use-cosmos-visuals! graph-ref sim-ref data iter-idx color-mode selected-id sel-idx cfg)
      (use-cosmos-sim! graph-ref sim-running?)
      [:div.cosmos-wrapper
       [cosmos-controls-bar {:cosmos-opts cosmos-opts :on-update-opts on-update-opts :on-fit-view fit-fn}]
       [cosmos-viewport mount-ref n-nodes n-links color-mode]])))

(defn cosmos-scatter-view
  "Mounts WebGL2 @cosmograph/cosmos GPU scatter & k-NN graph with controls."
  [props]
  [:f> cosmos-stage-inner props])
