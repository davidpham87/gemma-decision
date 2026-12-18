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

(defn- upload-cosmos-buffers!
  [^js g spec selected-idx]
  (when (and g (pos? (:n-nodes spec 0)))
    (let [dim (:dimensions spec 3)
          cfg (clj->js (:config spec))]
      (j/assoc! cfg "focusedPointIndex"
                (if (some? selected-idx) selected-idx js/undefined))
      (.setConfigPartial g cfg)
      (.setPointPositions g (fill-positions (:coords spec) dim)
                          #js {"dimensions" dim "dontRescale" true})
      (.setPointColors g (fill-colors (:colors spec)))
      (.setPointSizes g (fill-sizes (:sizes spec)))
      (.setLinks g (fill-links (:links spec)))
      (.render g 0.0 0)
      (.pause g)
      (.fitView g 150 0.14))))

(defn- cosmos-legend
  []
  [:div.legend-row
   [:span.legend-item [:span.legend-dot {:style {:background "#10b981"}}] "TP"]
   [:span.legend-item [:span.legend-dot {:style {:background "#64748b"}}] "TN"]
   [:span.legend-item [:span.legend-dot {:style {:background "#f59e0b"}}] "FP"]
   [:span.legend-item [:span.legend-dot {:style {:background "#f43f5e"}}] "FN"]
   [:span.legend-item [:span.legend-dot {:style {:background "#22d3ee"}}] "Flipped"]
   [:span.legend-item [:span.legend-dot {:style {:background "#e11d48"}}] "Unflippable"]])

(defn- use-cosmos-effects!
  [mount-ref graph-ref pts-ref spec sel-idx on-select-point]
  (react/useEffect
   (fn []
     (if-let [el (.-current mount-ref)]
       (let [on-click #(when-let [pt (nth (j/get pts-ref :current) % nil)]
                         (on-select-point (:id pt)))
             ^js g (Graph. el (make-init-config spec on-click))]
         (j/assoc! graph-ref :current g)
         (some-> (j/get g :ready) (.catch (fn [_] nil)))
         #(do (.destroy g) (j/assoc! graph-ref :current nil)))
       js/undefined))
   #js [])
  (react/useEffect
   #(do (when-let [^js g (j/get graph-ref :current)]
          (upload-cosmos-buffers! g spec sel-idx))
        js/undefined)
   #js [spec sel-idx]))

(defn- cosmos-stage-inner
  [{:keys [data iter-idx color-mode selected-id space-mode on-select-point]}]
  (let [mount-ref (react/useRef nil) graph-ref (react/useRef nil)
        pts (:audit_points data) pts-ref (react/useRef pts)
        sel-idx (first (keep-indexed #(when (= (:id %2) selected-id) %1) pts))
        spec (react/useMemo
              #(cosmos/build-cosmos-spec
                data {:iter-idx iter-idx :color-mode color-mode
                      :selected-id selected-id :space-mode space-mode})
              #js [data iter-idx color-mode selected-id space-mode])]
    (j/assoc! pts-ref :current pts)
    (use-cosmos-effects! mount-ref graph-ref pts-ref spec sel-idx on-select-point)
    [:div.stage-viewport
     [:div.canvas-mount {:ref mount-ref}]
     [:div.stage-hud
      [:span.hud-pill
       (str "@cosmograph/cosmos · " (:n-nodes spec) " pts · "
            (count (:links spec)) " k-NN links")]
      [:div.hud-pill [cosmos-legend]]]]))

(defn cosmos-scatter-view
  "Mounts WebGL2 @cosmograph/cosmos GPU scatter & k-NN graph."
  [props]
  [:f> cosmos-stage-inner props])
