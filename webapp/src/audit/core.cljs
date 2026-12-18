(ns audit.core
  "App shell & data loader for GoEmotions Anger APO & Radial Tree Auditor."
  (:require [audit.cosmos-view :as cosmos-view]
            [audit.fixture :as fixture]
            [audit.panels :as panels]
            [audit.state :as st]
            [audit.three-tree :as three-tree]
            [reagent.core :as r]
            [reagent.dom.client :as rdom]))

(defonce app-state
  (r/atom {:data fixture/fallback-data
           :source :fixture
           :iter-idx 0
           :selected-id 0
           :collapsed-ids #{}
           :color-mode :status
           :space-mode :3d
           :closs-kind :all
           :closs-query ""
           :selected-tree-node nil}))

(defonce ^:private react-root (atom nil))

(defn- fetch-audit-json!
  []
  (when (exists? js/fetch)
    (-> (js/fetch "./data/goemotions_audit.json")
        (.then (fn [^js resp]
                 (when (.-ok resp) (.json resp))))
        (.then (fn [raw]
                 (when raw
                   (let [d (js->clj raw :keywordize-keys true)
                         last-r (max 0 (dec (count (:iterations d))))
                         first-id (get-in d [:audit_points 0 :id] 0)]
                     (swap! app-state assoc
                            :data d :source :json
                            :iter-idx last-r :selected-id first-id)))))
        (.catch (fn [_] nil)))))

(defn- toggle-collapse!
  [nid]
  (swap! app-state update :collapsed-ids
         #(if (contains? % nid) (disj % nid) (conj % nid))))

(defn- header-controls
  [color-mode space-mode]
  [:div.header-meta
   (for [[m lbl] [[:status "Status"] [:flips "Flips"]
                  [:continuous-loss "Unflippable"]]]
     ^{:key m}
     [:button.btn {:class (when (= color-mode m) "btn-active")
                   :on-click #(swap! app-state assoc :color-mode m)}
      lbl])
   [:button.btn
    {:on-click #(swap! app-state update :space-mode
                       (fn [s] (if (= s :3d) :2d :3d)))}
    (if (= space-mode :3d) "3D Orbit" "2D Flat")]])

(defn- header-bar
  [{:keys [data source color-mode space-mode]}]
  (let [meta (:meta data)]
    [:header.app-header
     [:div.app-title-group
      [:h1 "GoEmotions Anger · APO & Radial Decision Tree Auditor"]
      [:p.app-subtitle
       (str (:model_id meta) " · " (:mrl_dim meta) "d · "
            (count (:audit_points data)) " audited test points · "
            (if (= source :json) "Live JSON" "Embedded Fixture"))]]
     [header-controls color-mode space-mode]]))

(defn- tree-stage-card
  [cur-iter active-path collapsed-ids selected-tree-node]
  [:section.panel-card {:aria-label "Three.js Radial Decision Tree"}
   [:div.panel-header
    [:h2.panel-title "Three.js Radial Decision Tree"]
    [:div.header-meta
     (when selected-tree-node
       [:span.badge
        (str "Node #" (:id selected-tree-node)
             " p=" (.toFixed (double (:p_anger selected-tree-node 0)) 2))])
     [:button.btn {:on-click #(swap! app-state assoc :collapsed-ids #{})}
      "Expand All"]]]
   [three-tree/radial-tree-view
    {:tree-data (:tree cur-iter) :active-path-ids active-path
     :collapsed-ids collapsed-ids :on-toggle-collapse toggle-collapse!
     :on-select-node #(swap! app-state assoc :selected-tree-node %)}]])

(defn- stage-section
  [{:keys [data iter-idx selected-id collapsed-ids color-mode space-mode
           selected-tree-node]} audit cur-iter]
  (let [pt (:point audit)
        paths (:tree_path_by_iter pt)
        r (st/clamp-iter data iter-idx)
        active-path (if (seq paths) (nth paths r []) [])]
    [:div.stage-grid
     [:section.panel-card {:aria-label "Cosmograph Embedding View"}
      [:div.panel-header
       [:h2.panel-title "Cosmograph GPU Scatter & k-NN Manifold"]
       [:span.badge (str "Selected #" (:test_idx pt))]]
      [cosmos-view/cosmos-scatter-view
       {:data data :iter-idx r :color-mode color-mode
        :selected-id selected-id :space-mode space-mode
        :on-select-point #(swap! app-state assoc :selected-id %)}]]
     [tree-stage-card cur-iter active-path collapsed-ids selected-tree-node]]))

(defn- right-panels-column
  [data cur-iter selected-id closs-kind closs-query]
  [:div {:style {:display "flex" :flex-direction "column" :gap "0.75rem"}}
   [panels/schema-inspector-panel {:iter-data cur-iter}]
   [panels/continuous-loss-panel
    {:data data :selected-id selected-id
     :kind-filter closs-kind :query closs-query
     :on-kind-filter #(swap! app-state assoc :closs-kind %)
     :on-query #(swap! app-state assoc :closs-query %)
     :on-select-point #(swap! app-state assoc :selected-id %)}]])

(defn- app-root
  []
  (let [st-val @app-state
        {:keys [data iter-idx selected-id closs-kind closs-query]} st-val
        r (st/clamp-iter data iter-idx)
        cur-iter (st/current-iteration data r)
        audit (st/point-audit-summary data r selected-id)]
    [:div.app-shell
     [header-bar st-val]
     [:main
      [panels/iteration-scrubber-panel
       {:data data :iter-idx r
        :on-change-iter #(swap! app-state assoc
                                :iter-idx (st/clamp-iter data %)
                                :selected-tree-node nil)}]
      [stage-section st-val audit cur-iter]
      [:div.panels-grid
       [panels/per-input-auditor-panel {:audit audit}]
       [right-panels-column data cur-iter selected-id closs-kind closs-query]]]]))

(defn ^:dev/after-load mount-root
  "Mounts or hot-reloads the Reagent application root."
  []
  (when-let [el (.getElementById js/document "root")]
    (let [root (or @react-root (reset! react-root (rdom/create-root el)))]
      (rdom/render root [app-root]))))

(defn init!
  "Application entrypoint."
  []
  (mount-root)
  (fetch-audit-json!))
