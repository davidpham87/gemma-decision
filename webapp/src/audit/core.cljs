(ns audit.core
  "App shell & data loader for GoEmotions Anger APO & Radial Tree Auditor."
  (:require [audit.cosmos-view :as cosmos-view]
            [audit.dataset-eval-panel :as ds-panel]
            [audit.dataset-eval-state :as ds-st]
            [audit.datasets-panel :as datasets-panel]
            [audit.examples-panel :as examples-panel]
            [audit.fixture :as fixture]
            [audit.ga-diagnostics-panel :as ga-panel]
            [audit.panels :as panels]
            [audit.policy-panel :as policy-panel]
            [audit.state :as st]
            [audit.three-tree :as three-tree]
            [reagent.core :as r]
            [reagent.dom.client :as rdom]))

(def default-cosmos-opts
  {:sim-running? false
   :render-links? true
   :curved-links? false
   :point-size-scale 2.0
   :link-opacity 0.25
   :min-cos 0.72
   :repulsion 0.9
   :link-spring 0.8
   :gravity 0.15})

(def default-datasets-eval
  {:manifest nil
   :cache {}
   :active-id nil
   :active-model nil
   :tau 0.5
   :scatter-mode :status
   :slice-key :all
   :query ""
   :selected-id nil
   :muted-ids #{}
   :loading? false
   :error nil})

(defonce app-state
  (r/atom {:data fixture/fallback-data
           :source :fixture
           :active-tab :audit
           :datasets-eval default-datasets-eval
           :replay-bundle nil
           :prosocial-bundle nil
           :ga-data nil
           :ga-selected-node nil
           :ga-audit-view :at25
           :replay-source :prosocial
           :replay-iter 0
           :replay-playing? false
           :cluster-snap-iter 50
           :cluster-snap-split :test
           :orth-data nil
           :iter-idx 0
           :selected-id 0
           :collapsed-ids #{}
           :color-mode :status
           :space-mode :3d
           :cosmos-opts default-cosmos-opts
           :fullscreen-panel nil
           :show-schema-choices? true
           :closs-kind :all
           :closs-query ""
           :selected-tree-node nil
           :datasets-catalog nil
           :datasets-examples nil
           :datasets-filters {:status "all" :domain "all"
                              :modality "all" :query ""}
           :datasets-sort :status
           :examples-dataset-id nil
           :examples-filters {:status "all" :modality "all" :query ""}
           :expanded-dataset-ids #{}
           :comment-drafts {}
           :proj-mode :full}))

(defonce ^:private react-root (atom nil))
(defonce ^:private esc-bound? (atom false))
(defonce ^:private native-fs-at (atom 0))
(defonce ^:private replay-timer (atom nil))

(defn- sync-native-fullscreen!
  [panel-key]
  (try
    (if panel-key
      (when-let [el (.getElementById js/document (str "panel-" (name panel-key)))]
        (when (and (.-fullscreenEnabled js/document) (.-requestFullscreen el))
          (reset! native-fs-at (.now js/Date))
          (-> (.requestFullscreen el) (.catch (fn [_] nil)))))
      (when (.-fullscreenElement js/document)
        (-> (.exitFullscreen js/document) (.catch (fn [_] nil)))))
    (catch :default _ nil)))

(defn- toggle-fullscreen!
  [panel-key]
  (let [next-panel (if (= (:fullscreen-panel @app-state) panel-key) nil panel-key)]
    (swap! app-state assoc :fullscreen-panel next-panel)
    (sync-native-fullscreen! next-panel)))

(defn- on-native-fs-change!
  []
  (let [elapsed (- (.now js/Date) @native-fs-at)]
    (when (and (nil? (.-fullscreenElement js/document))
               (:fullscreen-panel @app-state)
               (> elapsed 400))
      (swap! app-state assoc :fullscreen-panel nil))))

(defn- bind-escape-key!
  []
  (when (and (exists? js/window) (not @esc-bound?))
    (reset! esc-bound? true)
    (.addEventListener js/window "keydown"
                       (fn [^js e]
                         (when (and (= (.-key e) "Escape")
                                    (:fullscreen-panel @app-state))
                           (swap! app-state assoc :fullscreen-panel nil))))
    (.addEventListener js/document "fullscreenchange" on-native-fs-change!)))

(defn- fetch-json!
  [url on-ok]
  (when (exists? js/fetch)
    (-> (js/fetch url)
        (.then (fn [^js resp] (when (.-ok resp) (.json resp))))
        (.then (fn [raw] (when raw (on-ok (js->clj raw :keywordize-keys true)))))
        (.catch (fn [_] nil)))))

(defn- fetch-json-checked!
  [url on-ok on-err]
  (when (exists? js/fetch)
    (-> (js/fetch url)
        (.then (fn [^js resp]
                 (if (.-ok resp)
                   (.json resp)
                   (throw (js/Error. (str "HTTP " (.-status resp) " fetching " url))))))
        (.then (fn [raw] (on-ok (js->clj raw :keywordize-keys true))))
        (.catch (fn [e] (on-err (or (.-message e) (str "Failed to fetch " url))))))))

(defn- apply-dataset-selection!
  [ds-id ds-data]
  (let [best-id (ds-st/id-str (get-in ds-data [:meta :best_model_id]))
        bm (ds-st/active-model-entry ds-data best-id)
        tau (ds-st/clamp-tau (get-in bm [:metrics :best_tau] 0.5))
        first-id (get-in ds-data [:eval_samples 0 :id])]
    (swap! app-state update :datasets-eval
           #(-> %
                (assoc :active-id ds-id :active-model best-id :tau tau
                       :selected-id first-id :muted-ids #{} :slice-key :all
                       :query "" :loading? false :error nil)
                (assoc-in [:cache ds-id] ds-data)))))

(defn- dataset-data-url
  [ds-id]
  (let [entries (get-in @app-state [:datasets-eval :manifest :datasets])
        hit (some #(when (= (:id %) ds-id) (:data_url %)) entries)]
    (or hit (str "./data/datasets/" ds-id ".json"))))

(defn- load-dataset!
  [ds-id]
  (if-let [cached (get-in @app-state [:datasets-eval :cache ds-id])]
    (apply-dataset-selection! ds-id cached)
    (let [url (dataset-data-url ds-id)]
      (swap! app-state update :datasets-eval assoc
             :active-id ds-id :loading? true :error nil)
      (fetch-json-checked!
       url
       #(apply-dataset-selection! ds-id %)
       #(swap! app-state update :datasets-eval assoc :loading? false :error %)))))

(defn- load-datasets-manifest!
  []
  (when-not (get-in @app-state [:datasets-eval :manifest])
    (swap! app-state update :datasets-eval assoc :loading? true :error nil)
    (fetch-json-checked!
     "./data/datasets/catalog.json"
     (fn [m]
       (swap! app-state update :datasets-eval assoc :manifest m :loading? false :error nil)
       (when-let [first-id (get-in m [:datasets 0 :id])]
         (load-dataset! first-id)))
     #(swap! app-state update :datasets-eval assoc :loading? false :error %))))

(defn- select-dataset-model!
  [mid]
  (let [de (:datasets-eval @app-state)
        ds (get-in de [:cache (:active-id de)])
        m (ds-st/active-model-entry ds mid)
        tau (ds-st/clamp-tau (get-in m [:metrics :best_tau] 0.5))]
    (swap! app-state update :datasets-eval assoc :active-model mid :tau tau)))

(defn- toggle-dataset-mute!
  [jid]
  (swap! app-state update-in [:datasets-eval :muted-ids]
         #(if (contains? % jid) (disj % jid) (conj % jid))))

(defn- active-replay-bundle
  [s]
  (if (= (:replay-source s) :baseline)
    (:replay-bundle s)
    (or (:prosocial-bundle s) (:replay-bundle s))))

(defn- fetch-catalog-data!
  []
  (fetch-json! "./data/datasets_catalog.json"
               (fn [c] (swap! app-state assoc :datasets-catalog c)))
  (fetch-json! "./data/dataset_examples.json"
               (fn [e] (swap! app-state assoc :datasets-examples e))))

(defn- fetch-all-data!
  []
  (fetch-json! "./data/goemotions_audit.json"
               (fn [d]
                 (swap! app-state assoc :data d :source :json
                        :iter-idx (max 0 (dec (count (:iterations d))))
                        :selected-id (get-in d [:audit_points 0 :id] 0))))
  (fetch-json! "./data/goemotions_policy_apo_50iter_replay.json"
               (fn [b] (swap! app-state assoc :replay-bundle b)))
  (fetch-json! "./data/goemotions_prosocial_topic_50iter.json"
               (fn [p] (swap! app-state assoc :prosocial-bundle p
                              :replay-iter (max 0 (dec (count (:iterations p)))))))
  (fetch-json! "./data/goemotions_ga_continuation.json"
               (fn [g] (swap! app-state assoc :ga-data g)))
  (fetch-json! "./data/goemotions_orth_overfit_50iter.json"
               (fn [o] (swap! app-state assoc :orth-data o)))
  (fetch-catalog-data!))

(defn- stop-replay-timer!
  []
  (when-let [tid @replay-timer]
    (js/clearInterval tid)
    (reset! replay-timer nil))
  (swap! app-state assoc :replay-playing? false))

(defn- toggle-replay-play!
  []
  (if (:replay-playing? @app-state)
    (stop-replay-timer!)
    (let [n (count (:iterations (active-replay-bundle @app-state)))]
      (when (pos? n)
        (when (>= (:replay-iter @app-state) (dec n))
          (swap! app-state assoc :replay-iter 0))
        (swap! app-state assoc :replay-playing? true)
        (reset! replay-timer
                (js/setInterval
                 #(let [cur (:replay-iter @app-state)]
                    (if (>= cur (dec n))
                      (stop-replay-timer!)
                      (swap! app-state assoc :replay-iter (inc cur))))
                 420))))))

(defn- toggle-collapse!
  [nid]
  (swap! app-state update :collapsed-ids
         #(if (contains? % nid) (disj % nid) (conj % nid))))

(defn- audit-mode-buttons
  [color-mode space-mode]
  [:<>
   (for [[m lbl] [[:status "Status"] [:prob "P(Anger)"]
                  [:flips "Flips"] [:continuous-loss "Unflippable"]]]
     ^{:key m}
     [:button.btn {:class (when (= color-mode m) "btn-active")
                   :aria-pressed (= color-mode m)
                   :on-click #(swap! app-state assoc :color-mode m)} lbl])
   [:button.btn {:aria-pressed (= space-mode :3d)
                 :on-click #(swap! app-state update :space-mode (fn [s] (if (= s :3d) :2d :3d)))}
    (if (= space-mode :3d) "3D Orbit" "2D Flat")]])

(defn- open-datasets-tab!
  []
  (swap! app-state assoc :active-tab :datasets)
  (load-datasets-manifest!))

(defn- header-controls
  [active-tab color-mode space-mode]
  [:div.header-meta
   [:button.btn {:class (when (= active-tab :datasets) "btn-active")
                 :aria-pressed (= active-tab :datasets)
                 :on-click open-datasets-tab!} "Dataset Evaluator (6)"]
   (for [[tab lbl] [[:audit "WebGL Audit"]
                    [:policy "Policy & 50-Iter Replay"]
                    [:ga "GA & Node Diagnostics"]
                    [:catalog "Datasets & Embeddings"]
                    [:examples "Dataset Examples"]]]
     ^{:key tab}
     [:button.btn {:class (when (= active-tab tab) "btn-active")
                   :aria-pressed (= active-tab tab)
                   :on-click #(swap! app-state assoc :active-tab tab)} lbl])
   (when (= active-tab :audit)
     [audit-mode-buttons color-mode space-mode])])

(defn- header-bar
  [{:keys [data source active-tab color-mode space-mode]}]
  (let [meta (:meta data)]
    [:header.app-header
     [:div.app-title-group
      [:h1 "GoEmotions Anger · APO & Radial Decision Tree Auditor"]
      [:p.app-subtitle
       (str (:model_id meta) " · " (:mrl_dim meta) "d · "
            (count (:audit_points data)) " audited test points · "
            (if (= source :json) "Live JSON" "Embedded Fixture"))]]
     [header-controls active-tab color-mode space-mode]]))

(defn- schema-question-for-node
  [cur-iter node]
  (when-let [feat (:feature node)]
    (some #(when (= (:name %) feat) (:policy_question %)) (:schema cur-iter))))

(defn- tree-stage-header
  [selected-tree-node fs?]
  [:div.panel-header
   [:h2.panel-title "Three.js Radial Decision Tree"]
   [:div.header-meta
    (when selected-tree-node
      [:span.badge
       (str "Node #" (:id selected-tree-node)
            " p=" (.toFixed (double (:p_anger selected-tree-node 0)) 2))])
    [:button.btn {:on-click #(swap! app-state assoc :collapsed-ids #{})} "Expand All"]
    [:button.btn {:class (when fs? "btn-active")
                  :on-click #(toggle-fullscreen! :tree)}
     (if fs? "Exit Fullscreen" "Fullscreen")]]])

(defn- tree-stage-card
  [cur-iter active-path collapsed-ids selected-tree-node fs-panel]
  (let [fs? (= fs-panel :tree)
        q (schema-question-for-node cur-iter selected-tree-node)]
    [:section#panel-tree.panel-card {:class (when fs? "panel-fullscreen")
                                     :aria-label "Three.js Radial Decision Tree"}
     [tree-stage-header selected-tree-node fs?]
     (when q [:div.node-question-banner (str "Split Question: " q)])
     [three-tree/radial-tree-view
      {:tree-data (:tree cur-iter) :active-path-ids active-path
       :collapsed-ids collapsed-ids :on-toggle-collapse toggle-collapse!
       :on-select-node #(swap! app-state assoc :selected-tree-node %)}]]))

(defn- cosmos-stage-card
  [{:keys [data color-mode selected-id space-mode cosmos-opts fullscreen-panel]}
   r pt]
  (let [fs? (= fullscreen-panel :cosmos)]
    [:section#panel-cosmos.panel-card {:class (when fs? "panel-fullscreen")
                                       :aria-label "Cosmograph Embedding View"}
     [:div.panel-header
      [:h2.panel-title "Cosmograph GPU Scatter & k-NN Manifold"]
      [:div.header-meta
       [:span.badge (str "Selected #" (:test_idx pt))]
       [:button.btn {:class (when fs? "btn-active")
                     :on-click #(toggle-fullscreen! :cosmos)}
        (if fs? "Exit Fullscreen" "Fullscreen")]]]
     [cosmos-view/cosmos-scatter-view
      {:data data :iter-idx r :color-mode color-mode :selected-id selected-id
       :space-mode space-mode :cosmos-opts cosmos-opts
       :on-update-opts #(swap! app-state assoc-in [:cosmos-opts %1] %2)
       :on-select-point #(swap! app-state assoc :selected-id %)}]]))

(defn- stage-section
  [{:keys [data iter-idx collapsed-ids selected-tree-node fullscreen-panel]
    :as st-val} audit cur-iter]
  (let [pt (:point audit)
        paths (:tree_path_by_iter pt)
        r (st/clamp-iter data iter-idx)
        active-path (if (seq paths) (nth paths r []) [])]
    [:div.stage-grid
     [cosmos-stage-card st-val r pt]
     [tree-stage-card cur-iter active-path collapsed-ids
      selected-tree-node fullscreen-panel]]))

(defn- right-panels-column
  [{:keys [data selected-id closs-kind closs-query show-schema-choices?]} cur-iter]
  [:div {:style {:display "flex" :flex-direction "column" :gap "0.75rem"}}
   [panels/schema-inspector-panel
    {:iter-data cur-iter :show-choices? show-schema-choices?
     :on-toggle-choices #(swap! app-state update :show-schema-choices? not)}]
   [panels/continuous-loss-panel
    {:data data :selected-id selected-id
     :kind-filter closs-kind :query closs-query
     :on-kind-filter #(swap! app-state assoc :closs-kind %)
     :on-query #(swap! app-state assoc :closs-query %)
     :on-select-point #(swap! app-state assoc :selected-id %)}]])

(defn- audit-main-view
  [st-val r cur-iter audit]
  [:main
   [panels/iteration-scrubber-panel
    {:data (:data st-val) :iter-idx r
     :on-change-iter #(swap! app-state assoc :iter-idx (st/clamp-iter (:data st-val) %)
                             :selected-tree-node nil)}]
   [stage-section st-val audit cur-iter]
   [:div.panels-grid
    [panels/per-input-auditor-panel {:audit audit}]
    [right-panels-column st-val cur-iter]]])

(defn- policy-tab-view
  [{:keys [replay-source prosocial-bundle replay-iter replay-playing?
           orth-data cluster-snap-iter cluster-snap-split] :as st-val}]
  [:main
   [policy-panel/policy-replay-studio
    {:replay-bundle (active-replay-bundle st-val)
     :replay-source replay-source :has-prosocial? (some? prosocial-bundle)
     :replay-iter replay-iter :playing? replay-playing? :orth-data orth-data
     :snap-iter cluster-snap-iter :snap-split cluster-snap-split
     :on-set-source #(do (stop-replay-timer!)
                         (let [b (if (= % :baseline) (:replay-bundle @app-state) (:prosocial-bundle @app-state))]
                           (swap! app-state assoc :replay-source %
                                  :replay-iter (max 0 (dec (count (:iterations b)))))))
     :on-set-iter #(do (stop-replay-timer!) (swap! app-state assoc :replay-iter %))
     :on-toggle-play toggle-replay-play!
     :on-set-snap-iter #(swap! app-state assoc :cluster-snap-iter %)
     :on-set-snap-split #(swap! app-state assoc :cluster-snap-split %)}]])

(defn- ga-tab-view
  [{:keys [ga-data ga-selected-node ga-audit-view]}]
  [:main
   [ga-panel/ga-diagnostics-studio
    {:ga-data ga-data :selected-node ga-selected-node :audit-view ga-audit-view
     :on-select-node #(swap! app-state assoc :ga-selected-node %)
     :on-set-audit-view #(swap! app-state assoc :ga-audit-view %)}]])

(defn- datasets-tab-view
  [{:keys [datasets-eval]}]
  (let [{:keys [cache active-id]} datasets-eval]
    [:main
     [ds-panel/dataset-eval-studio
      (assoc datasets-eval
             :dataset (get cache active-id)
             :on-select-dataset load-dataset!
             :on-select-model select-dataset-model!
             :on-set-tau #(swap! app-state assoc-in [:datasets-eval :tau] (ds-st/clamp-tau %))
             :on-set-scatter-mode #(swap! app-state assoc-in [:datasets-eval :scatter-mode] %)
             :on-select-sample #(swap! app-state assoc-in [:datasets-eval :selected-id] %)
             :on-set-slice #(swap! app-state assoc-in [:datasets-eval :slice-key] %)
             :on-set-query #(swap! app-state assoc-in [:datasets-eval :query] %)
             :on-toggle-mute toggle-dataset-mute!
             :on-reset-muted #(swap! app-state assoc-in [:datasets-eval :muted-ids] #{}))]]))

(defn- toggle-dataset-expand!
  [ds-id]
  (swap! app-state update :expanded-dataset-ids
         #(if (contains? % ds-id) (disj % ds-id) (conj % ds-id))))

(defn- catalog-tab-view
  [{:keys [datasets-catalog datasets-filters datasets-sort proj-mode
           expanded-dataset-ids comment-drafts]}]
  [:main
   [datasets-panel/datasets-studio
    {:catalog datasets-catalog :filters datasets-filters
     :sort-key datasets-sort :proj-mode proj-mode
     :expanded-ids expanded-dataset-ids :comment-drafts comment-drafts
     :on-update-filter #(swap! app-state assoc-in [:datasets-filters %1] %2)
     :on-set-sort #(swap! app-state assoc :datasets-sort %)
     :on-set-proj-mode #(swap! app-state assoc :proj-mode %)
     :on-toggle-expand toggle-dataset-expand!
     :on-update-draft #(swap! app-state assoc-in [:comment-drafts %1 %2] %3)
     :on-jump-examples #(swap! app-state assoc :active-tab :examples
                               :examples-dataset-id %)}]])

(defn- examples-tab-view
  [{:keys [datasets-catalog datasets-examples examples-filters
           examples-dataset-id]}]
  [:main
   [examples-panel/examples-studio
    {:catalog datasets-catalog :examples-data datasets-examples
     :filters examples-filters :selected-id examples-dataset-id
     :on-update-filter #(swap! app-state assoc-in [:examples-filters %1] %2)
     :on-select-dataset #(swap! app-state assoc :examples-dataset-id %)
     :on-view-catalog #(swap! app-state assoc :active-tab :catalog
                              :expanded-dataset-ids #{%})}]])

(defn- app-root
  []
  (let [{:keys [data iter-idx selected-id active-tab] :as st-val} @app-state
        r (st/clamp-iter data iter-idx)
        cur-iter (st/current-iteration data r)
        audit (st/point-audit-summary data r selected-id)]
    [:div.app-shell
     [header-bar st-val]
     (case active-tab
       :datasets [datasets-tab-view st-val]
       :policy   [policy-tab-view st-val]
       :ga       [ga-tab-view st-val]
       :catalog  [catalog-tab-view st-val]
       :examples [examples-tab-view st-val]
       [audit-main-view st-val r cur-iter audit])]))

(defn ^:dev/after-load mount-root
  "Mounts or hot-reloads the Reagent application root."
  []
  (when-let [el (.getElementById js/document "root")]
    (let [root (or @react-root (reset! react-root (rdom/create-root el)))]
      (rdom/render root [app-root]))))

(defn init!
  "Application entrypoint."
  []
  (bind-escape-key!)
  (mount-root)
  (fetch-all-data!))
