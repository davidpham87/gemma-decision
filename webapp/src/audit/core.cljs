(ns audit.core
  "App shell, hash-routed navigation, and data loader."
  (:require [audit.cosmos-view :as cosmos-view]
            [audit.dataset-eval-panel :as ds-panel]
            [audit.dataset-eval-state :as ds-st]
            [audit.datasets-panel :as datasets-panel]
            [audit.datasets-state :as ds]
            [audit.diag-panel :as diag-panel]
            [audit.examples-panel :as examples-panel]
            [audit.fixture :as fixture]
            [audit.ga-diagnostics-panel :as ga-panel]
            [audit.nav-select :as nav]
            [audit.panels :as panels]
            [audit.policy-panel :as policy-panel]
            [audit.router :as router]
            [audit.state :as st]
            [audit.theme :as theme]
            [audit.tree-audit-panel :as tree-audit]
            [audit.tree-audit-state :as tas]
            [reagent.core :as r]
            [reagent.dom.client :as rdom]))

(def default-cosmos-opts
  {:sim-running? false :render-links? true :curved-links? false
   :point-size-scale 2.0 :link-opacity 0.25 :min-cos 0.72
   :repulsion 0.9 :link-spring 0.8 :gravity 0.15})

(def default-datasets-eval
  {:manifest nil :cache {} :active-id nil :active-model nil :tau 0.5
   :scatter-mode :status :slice-key :all :query "" :selected-id nil
   :muted-ids #{} :loading? false :error nil})

(defonce app-state
  (r/atom {:data fixture/fallback-data :source :fixture
           :active-tab :audit :datasets-eval default-datasets-eval
           :replay-bundle nil :prosocial-bundle nil :ga-data nil
           :ga-selected-node nil :ga-audit-view :at25 :replay-source :prosocial
           :replay-iter 0 :replay-playing? false :cluster-snap-iter 50
           :cluster-snap-split :test :orth-data nil :iter-idx 0 :selected-id 0
           :collapsed-ids #{} :color-mode :status :space-mode :3d
           :cosmos-opts default-cosmos-opts :fullscreen-panel nil
           :show-schema-choices? true :closs-kind :all :closs-query ""
           :selected-tree-node nil :datasets-catalog nil :datasets-examples nil
           :datasets-filters ds/default-datasets-filters :datasets-sort :status
           :examples-dataset-id nil :examples-filters ds/default-examples-filters
           :expanded-dataset-ids #{} :comment-drafts {} :proj-mode :full
           :tree-reviews (tree-audit/load-reviews!) :tree-audit-slice :boundary
           :tree-audit-limit 6 :diag-bundles {} :diag-model-id nil :diag-state {}}))

(defonce ^:private react-root (atom nil))
(defonce ^:private listeners-bound? (atom false))
(defonce ^:private native-fs-at (atom 0))
(defonce ^:private replay-timer (atom nil))

(defn- sync-route-meta!
  [push?]
  (let [s @app-state
        tab (:active-tab s)
        ds-id (router/active-ds-for-tab s)]
    (router/sync-hash! tab ds-id push?)
    (router/sync-document-title! tab ds-id)))

(defn- sync-native-fullscreen!
  [panel-key]
  (try
    (if panel-key
      (when-let [el (.getElementById js/document
                                     (str "panel-" (name panel-key)))]
        (when (and (.-fullscreenEnabled js/document) (.-requestFullscreen el))
          (reset! native-fs-at (.now js/Date))
          (-> (.requestFullscreen el) (.catch (fn [_] nil)))))
      (when (.-fullscreenElement js/document)
        (-> (.exitFullscreen js/document) (.catch (fn [_] nil)))))
    (catch :default _ nil)))

(defn- toggle-fullscreen!
  [panel-key]
  (let [next-p (when (not= (:fullscreen-panel @app-state) panel-key) panel-key)]
    (swap! app-state assoc :fullscreen-panel next-p)
    (sync-native-fullscreen! next-p)))

(defn- on-native-fs-change!
  []
  (when (and (nil? (.-fullscreenElement js/document))
             (:fullscreen-panel @app-state)
             (> (- (.now js/Date) @native-fs-at) 400))
    (swap! app-state assoc :fullscreen-panel nil)))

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
        (.then (fn [^js r]
                 (if (.-ok r)
                   (.json r)
                   (throw (js/Error. (str "HTTP " (.-status r) " · " url))))))
        (.then (fn [raw] (on-ok (js->clj raw :keywordize-keys true))))
        (.catch (fn [e] (on-err (or (.-message e) (str "Fetch failed: " url))))))))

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
                (assoc-in [:cache ds-id] ds-data)))
    (when (= (:active-tab @app-state) :datasets)
      (sync-route-meta! false))))

(defn- dataset-data-url
  [ds-id]
  (let [entries (get-in @app-state [:datasets-eval :manifest :datasets])
        hit (some #(when (= (:id %) ds-id) (:data_url %)) entries)]
    (or hit (str "./data/datasets/" ds-id ".json"))))

(defn- load-dataset!
  ([ds-id] (load-dataset! ds-id false))
  ([ds-id push?]
   (if-let [cached (get-in @app-state [:datasets-eval :cache ds-id])]
     (do (apply-dataset-selection! ds-id cached)
         (when push? (sync-route-meta! true)))
     (do (swap! app-state update :datasets-eval assoc
                :active-id ds-id :loading? true :error nil)
         (when push? (sync-route-meta! true))
         (fetch-json-checked!
          (dataset-data-url ds-id) #(apply-dataset-selection! ds-id %)
          #(swap! app-state update :datasets-eval assoc
                  :loading? false :error %))))))

(defn- load-datasets-manifest!
  [preferred-id]
  (if-let [manifest (get-in @app-state [:datasets-eval :manifest])]
    (when-let [tid (or preferred-id
                       (get-in @app-state [:datasets-eval :active-id])
                       (get-in manifest [:datasets 0 :id]))]
      (load-dataset! tid false))
    (do
      (swap! app-state update :datasets-eval assoc :loading? true :error nil)
      (fetch-json-checked!
       "./data/datasets/catalog.json"
       (fn [m]
         (swap! app-state update :datasets-eval assoc
                :manifest m :loading? false :error nil)
         (when-let [tid (or preferred-id (get-in m [:datasets 0 :id]))]
           (load-dataset! tid false)))
       #(swap! app-state update :datasets-eval assoc
               :loading? false :error %)))))

(defn- apply-route!
  [{:keys [tab ds]} push?]
  (case tab
    :datasets (do (swap! app-state assoc :active-tab :datasets)
                  (load-datasets-manifest!
                   (when (ds/evaluator-dataset? ds) ds)))
    :examples (swap! app-state assoc :active-tab :examples
                     :examples-dataset-id ds)
    :catalog  (swap! app-state assoc :active-tab :catalog
                     :expanded-dataset-ids (if ds #{ds} #{}))
    :diag     (swap! app-state assoc :active-tab :diag :diag-model-id ds)
    (swap! app-state assoc :active-tab (or tab :audit)))
  (sync-route-meta! push?))

(defn- jump-to-examples!
  [ds-id]
  (swap! app-state assoc :active-tab :examples
         :examples-filters ds/default-examples-filters
         :examples-dataset-id ds-id)
  (sync-route-meta! true))

(defn- jump-to-catalog!
  [ds-id]
  (swap! app-state assoc :active-tab :catalog
         :datasets-filters ds/default-datasets-filters
         :expanded-dataset-ids (if ds-id #{ds-id} #{}))
  (sync-route-meta! true))

(defn- jump-to-evaluator!
  [ds-id]
  (swap! app-state assoc :active-tab :datasets)
  (load-datasets-manifest! ds-id)
  (sync-route-meta! true))

(defn- select-primary-tab!
  [tab]
  (swap! app-state assoc :active-tab tab)
  (when (= tab :datasets) (load-datasets-manifest! nil))
  (sync-route-meta! true))

(defn- bind-window-listeners!
  []
  (when (and (exists? js/window) (not @listeners-bound?))
    (reset! listeners-bound? true)
    (.addEventListener
     js/window "keydown"
     (fn [^js e]
       (when (and (= (.-key e) "Escape") (:fullscreen-panel @app-state))
         (swap! app-state assoc :fullscreen-panel nil))))
    (.addEventListener js/document "fullscreenchange" on-native-fs-change!)
    (router/bind-hashchange! #(apply-route! % false))))

(defn- select-dataset-model!
  [mid]
  (let [de (:datasets-eval @app-state)
        m (ds-st/active-model-entry (get-in de [:cache (:active-id de)]) mid)
        tau (ds-st/clamp-tau (get-in m [:metrics :best_tau] 0.5))]
    (swap! app-state update :datasets-eval assoc :active-model mid :tau tau)))

(defn- active-replay-bundle
  [s]
  (if (= (:replay-source s) :baseline)
    (:replay-bundle s)
    (or (:prosocial-bundle s) (:replay-bundle s))))

(defn- fetch-all-data!
  []
  (diag-panel/load-diag-manifest! app-state)
  (fetch-json! "./data/goemotions_audit.json"
               #(swap! app-state assoc :data % :source :json
                       :iter-idx (max 0 (dec (count (:iterations %))))
                       :selected-id (get-in % [:audit_points 0 :id] 0)))
  (fetch-json! "./data/goemotions_policy_apo_50iter_replay.json"
               #(swap! app-state assoc :replay-bundle %))
  (fetch-json! "./data/goemotions_prosocial_topic_50iter.json"
               #(swap! app-state assoc :prosocial-bundle %
                       :replay-iter (max 0 (dec (count (:iterations %))))))
  (fetch-json! "./data/goemotions_ga_continuation.json"
               #(swap! app-state assoc :ga-data %))
  (fetch-json! "./data/goemotions_orth_overfit_50iter.json"
               #(swap! app-state assoc :orth-data %))
  (fetch-json! "./data/datasets_catalog.json"
               #(swap! app-state assoc :datasets-catalog %))
  (fetch-json! "./data/dataset_examples.json"
               #(swap! app-state assoc :datasets-examples %)))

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

(defn- toggle-set-item!
  [k id]
  (swap! app-state update k #(if (contains? % id) (disj % id) (conj % id))))

(defn- audit-mode-buttons
  [color-mode space-mode]
  [:div.header-meta
   [:div.header-meta {:role "group" :aria-label "WebGL audit color mode"}
    (for [[m lbl] [[:status "Status"] [:prob "P(Anger)"]
                   [:flips "Flips"] [:continuous-loss "Unflippable"]]]
      ^{:key m}
      [:button.btn {:type "button" :aria-pressed (= color-mode m)
                    :class (when (= color-mode m) "btn-active")
                    :on-click #(swap! app-state assoc :color-mode m)} lbl])]
   [:button.btn {:type "button" :aria-pressed (= space-mode :3d)
                 :on-click #(swap! app-state update :space-mode
                                   (fn [s] (if (= s :3d) :2d :3d)))}
    (if (= space-mode :3d) "Switch to 2D" "Switch to 3D")]])

(defn- header-bar
  [{:keys [active-tab color-mode space-mode] :as st-val}]
  (let [sctx (router/subtitle-ctx st-val)
        ds-id (router/active-ds-for-tab st-val)]
    [:header.app-header
     [:div.app-title-group
      [:h1 (router/route-title active-tab)]
      [:p.app-subtitle (router/route-subtitle active-tab sctx)]]
     [:div.sr-only {:role "status" :aria-live "polite"}
      (router/route-announcement active-tab ds-id)]
     [:div.header-meta
      [nav/primary-nav {:active-tab active-tab :eval-count (:eval-count sctx)
                        :catalog-count (:catalog-count sctx)
                        :on-select-tab select-primary-tab!}]
      [:button.btn {:type "button" :class (when (= active-tab :diag) "btn-active")
                    :on-click #(select-primary-tab! :diag)} "Diagnostics"]
      [theme/theme-toggle-button]
      (when (= active-tab :audit) [audit-mode-buttons color-mode space-mode])]]))

(defn- save-tree-review! [rkey entry]
  (let [nr (tas/set-review (:tree-reviews @app-state) rkey entry)]
    (tree-audit/save-reviews! nr)
    (swap! app-state assoc :tree-reviews nr)))
(defn- clear-tree-review! [rkey]
  (let [nr (tas/clear-review (:tree-reviews @app-state) rkey)]
    (tree-audit/save-reviews! nr)
    (swap! app-state assoc :tree-reviews nr)))
(defn- clear-all-tree-reviews! []
  (tree-audit/save-reviews! {})
  (swap! app-state assoc :tree-reviews {}))
(defn- select-tree-node! [node]
  (swap! app-state assoc :selected-tree-node node :tree-audit-limit 6))

(defn- cosmos-stage-card
  [{:keys [data color-mode selected-id space-mode cosmos-opts
           fullscreen-panel]} r pt]
  (let [fs? (= fullscreen-panel :cosmos)]
    [:section#panel-cosmos.panel-card {:class (when fs? "panel-fullscreen")
                                       :aria-label "Cosmograph Embedding View"}
     [:div.panel-header
      [:h2.panel-title "Cosmograph GPU Scatter & k-NN Manifold"]
      [:div.header-meta
       [:span.badge (str "Selected #" (:test_idx pt))]
       [:button.btn {:type "button" :class (when fs? "btn-active")
                     :on-click #(toggle-fullscreen! :cosmos)}
        (if fs? "Exit Fullscreen" "Fullscreen")]]]
     [cosmos-view/cosmos-scatter-view
      {:data data :iter-idx r :color-mode color-mode :selected-id selected-id
       :space-mode space-mode :cosmos-opts cosmos-opts
       :on-update-opts #(swap! app-state assoc-in [:cosmos-opts %1] %2)
       :on-select-point #(swap! app-state assoc :selected-id %)}]]))

(defn- audit-side-panels
  [{:keys [data selected-id closs-kind closs-query show-schema-choices?]}
   cur-iter]
  [:div {:style {:display "flex" :flex-direction "column" :gap "0.75rem"}}
   [panels/schema-inspector-panel
    {:iter-data cur-iter :show-choices? show-schema-choices?
     :on-toggle-choices #(swap! app-state update :show-schema-choices? not)}]
   [panels/continuous-loss-panel
    {:data data :selected-id selected-id :kind-filter closs-kind
     :query closs-query :on-kind-filter #(swap! app-state assoc :closs-kind %)
     :on-query #(swap! app-state assoc :closs-query %)
     :on-select-point #(swap! app-state assoc :selected-id %)}]])

(defn- tree-card-props
  [s r cur-iter pt]
  (let [paths (:tree_path_by_iter pt)
        ap (if (seq paths) (nth paths r []) [])]
    {:data (:data s) :iter-idx r :iter-data cur-iter :active-path ap
     :collapsed-ids (:collapsed-ids s) :selected-node (:selected-tree-node s)
     :active-point pt :fs? (= (:fullscreen-panel s) :tree)
     :reviews (:tree-reviews s) :slice-key (:tree-audit-slice s)
     :limit (:tree-audit-limit s) :on-select-node select-tree-node!
     :on-toggle-collapse #(toggle-set-item! :collapsed-ids %)
     :on-expand-all #(swap! app-state assoc :collapsed-ids #{})
     :on-toggle-fs #(toggle-fullscreen! :tree)
     :on-set-slice #(swap! app-state assoc :tree-audit-slice %
                           :tree-audit-limit 6)
     :on-set-limit #(swap! app-state assoc :tree-audit-limit %)
     :on-set-review save-tree-review! :on-clear-review clear-tree-review!
     :on-clear-all-reviews clear-all-tree-reviews!
     :on-focus-point #(swap! app-state assoc :selected-id %)}))

(defn- audit-main-view
  [st-val r cur-iter audit]
  [:main
   [panels/iteration-scrubber-panel
    {:data (:data st-val) :iter-idx r
     :on-change-iter #(swap! app-state assoc :iter-idx
                             (st/clamp-iter (:data st-val) %)
                             :selected-tree-node nil)}]
   [:div.stage-grid
    [cosmos-stage-card st-val r (:point audit)]
    [tree-audit/tree-stage-card (tree-card-props st-val r cur-iter (:point audit))]]
   [:div.panels-grid
    [panels/per-input-auditor-panel
     {:audit audit :on-select-tree-node select-tree-node!}]
    [audit-side-panels st-val cur-iter]]])

(defn- policy-tab-view
  [{:keys [replay-source prosocial-bundle replay-iter replay-playing?
           orth-data cluster-snap-iter cluster-snap-split] :as st-val}]
  (let [set-src #(do (stop-replay-timer!)
                     (let [k (if (= % :baseline) :replay-bundle :prosocial-bundle)
                           iters (:iterations (get @app-state k))]
                       (swap! app-state assoc :replay-source %
                              :replay-iter (max 0 (dec (count iters))))))]
    [:main
     [policy-panel/policy-replay-studio
      {:replay-bundle (active-replay-bundle st-val)
       :replay-source replay-source :has-prosocial? (some? prosocial-bundle)
       :replay-iter replay-iter :playing? replay-playing? :orth-data orth-data
       :snap-iter cluster-snap-iter :snap-split cluster-snap-split
       :on-set-source set-src :on-toggle-play toggle-replay-play!
       :on-set-iter #(do (stop-replay-timer!)
                         (swap! app-state assoc :replay-iter %))
       :on-set-snap-iter #(swap! app-state assoc :cluster-snap-iter %)
       :on-set-snap-split #(swap! app-state assoc :cluster-snap-split %)}]]))

(defn- ga-tab-view
  [{:keys [ga-data ga-selected-node ga-audit-view]}]
  [:main
   [ga-panel/ga-diagnostics-studio
    {:ga-data ga-data :selected-node ga-selected-node :audit-view ga-audit-view
     :on-select-node #(swap! app-state assoc :ga-selected-node %)
     :on-set-audit-view #(swap! app-state assoc :ga-audit-view %)}]])

(defn- datasets-tab-view
  [{:keys [datasets-eval]}]
  (let [set-ev (fn [k] #(swap! app-state assoc-in [:datasets-eval k] %))
        toggle-m #(swap! app-state update-in [:datasets-eval :muted-ids]
                         (fn [s] (if (s %) (disj s %) (conj s %))))]
    [:main
     [ds-panel/dataset-eval-studio
      (assoc datasets-eval
             :dataset (get-in datasets-eval [:cache (:active-id datasets-eval)])
             :on-select-dataset #(load-dataset! % true)
             :on-select-model select-dataset-model!
             :on-set-tau #((set-ev :tau) (ds-st/clamp-tau %))
             :on-set-scatter-mode (set-ev :scatter-mode)
             :on-select-sample (set-ev :selected-id)
             :on-set-slice (set-ev :slice-key)
             :on-set-query (set-ev :query)
             :on-toggle-mute toggle-m
             :on-reset-muted #((set-ev :muted-ids) #{})
             :on-view-catalog jump-to-catalog!
             :on-jump-examples jump-to-examples!)]]))

(defn- catalog-tab-view
  [{:keys [datasets-catalog datasets-filters datasets-sort proj-mode
           expanded-dataset-ids comment-drafts]}]
  [:main
   [datasets-panel/datasets-studio
    {:catalog datasets-catalog :filters datasets-filters
     :sort-key datasets-sort :proj-mode proj-mode
     :expanded-ids expanded-dataset-ids :comment-drafts comment-drafts
     :on-update-filter #(swap! app-state assoc-in [:datasets-filters %1] %2)
     :on-reset-filters #(swap! app-state assoc :datasets-sort :status
                               :datasets-filters ds/default-datasets-filters)
     :on-set-sort #(swap! app-state assoc :datasets-sort %)
     :on-set-proj-mode #(swap! app-state assoc :proj-mode %)
     :on-toggle-expand #(do (toggle-set-item! :expanded-dataset-ids %)
                            (sync-route-meta! false))
     :on-update-draft #(swap! app-state assoc-in [:comment-drafts %1 %2] %3)
     :on-jump-examples jump-to-examples! :on-jump-evaluator jump-to-evaluator!}]])

(defn- examples-tab-view
  [{:keys [datasets-catalog datasets-examples examples-filters
           examples-dataset-id]}]
  [:main
   [examples-panel/examples-studio
    {:catalog datasets-catalog :examples-data datasets-examples
     :filters examples-filters :selected-id examples-dataset-id
     :on-update-filter #(swap! app-state assoc-in [:examples-filters %1] %2)
     :on-reset-filters #(swap! app-state assoc
                               :examples-filters ds/default-examples-filters)
     :on-select-dataset #(do (swap! app-state assoc :examples-dataset-id %)
                             (sync-route-meta! true))
     :on-view-catalog jump-to-catalog! :on-jump-evaluator jump-to-evaluator!}]])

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
       :diag     [diag-panel/diag-tab-view app-state sync-route-meta!]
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
  (bind-window-listeners!)
  (apply-route! (router/read-current-route) false)
  (mount-root)
  (fetch-all-data!))
