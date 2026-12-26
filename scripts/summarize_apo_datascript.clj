(ns summarize-apo-datascript
  "Load APO SQLite DB into DataScript and emit Datalog summary + ASCII table."
  (:require [clojure.edn :as edn]
            [clojure.java.io :as io]
            [clojure.string :as str]
            [datascript.core :as d])
  (:import [java.sql DriverManager ResultSet]))

(def ds-schema
  {:ds/id      {:db/unique :db.unique/identity}
   :run/id     {:db/unique :db.unique/identity}
   :run/ds     {:db/valueType :db.type/ref}
   :metric/key {:db/unique :db.unique/identity}
   :metric/run {:db/valueType :db.type/ref}
   :rubric/key {:db/unique :db.unique/identity}
   :rubric/run {:db/valueType :db.type/ref}
   :vibe/run   {:db/unique :db.unique/identity
                :db/valueType :db.type/ref}
   :speed/run  {:db/unique :db.unique/identity
                :db/valueType :db.type/ref}})

(defn- rs-maps [^ResultSet rs]
  (let [meta (.getMetaData rs)
        n    (.getColumnCount meta)
        cols (mapv #(keyword (.getColumnLabel meta (inc %))) (range n))]
    (loop [acc []]
      (if (.next rs)
        (let [vals (map #(.getObject rs (inc %)) (range n))]
          (recur (conj acc (zipmap cols vals))))
        acc))))

(defn- query-sql [conn sql]
  (with-open [st (.createStatement conn)
              rs (.executeQuery st sql)]
    (rs-maps rs)))

(defn- ds-tx [rows]
  (mapv (fn [r]
          {:ds/id     (:dataset_id r)
           :ds/group  (:group_name r)
           :ds/target (:target_name r)
           :ds/n-tot  (:n_total r)
           :ds/n-test (:n_test r)
           :ds/mods   (:modalities r)})
        rows))

(defn- run-tx [rows]
  (mapv (fn [r]
          {:run/id       (:run_id r)
           :run/ds       [:ds/id (:dataset_id r)]
           :run/mode     (:policy_mode r)
           :run/iters    (:n_iters r)
           :run/accepted (:n_accepted r)
           :run/judgs    (:n_judgments r)
           :run/trees    (:n_trees r)
           :run/elapsed  (:elapsed_sec r)})
        rows))

(defn- metric-tx [rows]
  (mapv (fn [r]
          {:metric/key   (str (:run_id r) "|" (:stage r) "|" (:split r))
           :metric/run   [:run/id (:run_id r)]
           :metric/stage (:stage r)
           :metric/split (:split r)
           :metric/auc   (:roc_auc r)
           :metric/pr    (:pr_auc r)
           :metric/f1    (:f1 r)
           :metric/ll    (:log_loss r)})
        rows))

(defn- rubric-tx [rows]
  (mapv (fn [r]
          {:rubric/key (str (:run_id r) "|" (:judgment_id r))
           :rubric/run [:run/id (:run_id r)]
           :rubric/id  (:judgment_id r)
           :rubric/agg (:aggregator r)
           :rubric/r   (:mean_r r)
           :rubric/u   (:mean_u r)})
        rows))

(defn- vibe-tx [rows]
  (mapv (fn [r]
          {:vibe/run     [:run/id (:run_id r)]
           :vibe/reviews (:n_reviews r)
           :vibe/live    (:live_vibe_calls r)
           :vibe/lhit    (:local_cache_hit_pct r)
           :vibe/kvhit   (:provider_cache_hit_pct r)
           :vibe/cost    (:total_cost_usd r)})
        rows))

(defn- speed-tx [rows]
  (mapv (fn [r]
          {:speed/run    [:run/id (:run_id r)]
           :speed/it-min (:iters_per_min r)
           :speed/p50    (:p50_ms r)
           :speed/mean   (:mean_ms r)
           :speed/cmat   (:stage2b_c_mat_m_docs_s r)})
        rows))

(defn- strip-nils [tx]
  (mapv #(into {} (remove (comp nil? val)) %) tx))

(defn load-datascript-db [db-path]
  (Class/forName "org.sqlite.JDBC")
  (with-open [conn (DriverManager/getConnection (str "jdbc:sqlite:" db-path))]
    (let [txs (map strip-nils
                   [(ds-tx (query-sql conn "SELECT * FROM datasets"))
                    (run-tx (query-sql conn "SELECT * FROM runs"))
                    (metric-tx (query-sql conn "SELECT * FROM metrics"))
                    (rubric-tx (query-sql conn "SELECT * FROM rubrics"))
                    (vibe-tx (query-sql conn "SELECT * FROM vibe_telemetry"))
                    (speed-tx
                      (query-sql conn "SELECT * FROM speed_benchmarks"))])]
      (reduce d/db-with (d/empty-db ds-schema) txs))))

(defn q-leaderboard [db]
  (->> (d/q '[:find ?ds ?grp ?it ?acc ?auc ?pr ?f1 ?ll ?el
              :where
              [?d :ds/id ?ds] [?d :ds/group ?grp]
              [?r :run/ds ?d] [?r :run/iters ?it]
              [?r :run/accepted ?acc] [?r :run/elapsed ?el]
              [?m :metric/run ?r] [?m :metric/stage "final"]
              [?m :metric/split "test"] [?m :metric/auc ?auc]
              [?m :metric/pr ?pr] [?m :metric/f1 ?f1]
              [(get-else $ ?m :metric/ll -1.0) ?ll]]
            db)
       (map (fn [[ds grp it acc auc pr f1 ll el]]
              {:dataset ds :group grp :iters it :accepted acc
               :auc auc :pr pr :f1 f1
               :ll (when (>= ll 0.0) ll) :elapsed-s el}))
       (sort-by (juxt :group :dataset))
       vec))

(defn q-group-stats [board]
  (->> (group-by :group board)
       (map (fn [[g rows]]
              (let [n (count rows)
                    avg (fn [k] (/ (reduce + 0.0 (keep k rows)) (max n 1)))]
                [g {:count n
                    :mean-auc (Double/parseDouble
                                (format "%.4f" (avg :auc)))
                    :mean-f1  (Double/parseDouble
                                (format "%.4f" (avg :f1)))}])))
       (into (sorted-map))))

(defn q-agg-freqs [db]
  (->> (d/q '[:find ?agg ?k
              :where
              [?e :rubric/key ?k]
              [?e :rubric/agg ?agg]]
            db)
       (map first)
       frequencies
       (into (sorted-map))))

(defn q-vibe-summary [db]
  (->> (d/q '[:find ?ds ?rev ?live ?lh ?kv ?cost
              :where
              [?d :ds/id ?ds]
              [?r :run/ds ?d]
              [?v :vibe/run ?r]
              [?v :vibe/reviews ?rev]
              [?v :vibe/live ?live]
              [?v :vibe/lhit ?lh]
              [?v :vibe/kvhit ?kv]
              [?v :vibe/cost ?cost]]
            db)
       (map (fn [[ds rev live lh kv cost]]
              {:dataset ds :reviews rev :live live
               :local-hit-pct lh :kv-hit-pct kv :cost-usd cost}))
       (sort-by :dataset)
       vec))

(defn- fmt-num [x w p]
  (if (number? x)
    (format (str "%" w "." p "f") (double x))
    (format (str "%" w "s") "-")))

(defn- fmt-row [r]
  (let [ds (subs (:dataset r) 0 (min 18 (count (:dataset r))))]
    (format "%-18s %4d %4d %6s %6s %6s %6s %7s"
            ds (:iters r) (:accepted r)
            (fmt-num (:auc r) 6 4) (fmt-num (:pr r) 6 4)
            (fmt-num (:f1 r) 6 4) (fmt-num (:ll r) 6 4)
            (fmt-num (:elapsed-s r) 7 1))))

(defn format-ascii-table [board]
  (let [rule (apply str (repeat 78 "-"))
        hdr  (format "%-18s %4s %4s %6s %6s %6s %6s %7s"
                     "dataset" "it" "acc" "AUC" "PR" "F1" "LL" "sec")]
    (str/join "\n" (concat [rule hdr rule] (map fmt-row board) [rule]))))

(defn q-xgb-comparison [db]
  (->> (d/q '[:find ?ds ?a-auc ?a-f1 ?e-auc ?e-f1 ?q-auc ?q-f1
              :where
              [?d :ds/id ?ds] [?r :run/ds ?d]
              [?ma :metric/run ?r] [?ma :metric/stage "final"]
              [?ma :metric/split "test"]
              [?ma :metric/auc ?a-auc] [?ma :metric/f1 ?a-f1]
              [?me :metric/run ?r] [?me :metric/stage "xgb_embeddings"]
              [?me :metric/split "test"]
              [?me :metric/auc ?e-auc] [?me :metric/f1 ?e-f1]
              [?mq :metric/run ?r] [?mq :metric/stage "xgb_questions"]
              [?mq :metric/split "test"]
              [?mq :metric/auc ?q-auc] [?mq :metric/f1 ?q-f1]]
            db)
       (map (fn [[ds aa af ea ef qa qf]]
              {:dataset ds :apo-auc aa :apo-f1 af
               :xgb-emb-auc ea :xgb-emb-f1 ef
               :xgb-q-auc qa :xgb-q-f1 qf}))
       (sort-by :dataset)
       vec))

(defn- fmt-xgb-row [r]
  (let [ds (subs (:dataset r) 0 (min 18 (count (:dataset r))))]
    (format "%-18s %6s %6s | %6s %6s | %6s %6s"
            ds (fmt-num (:apo-auc r) 6 4) (fmt-num (:apo-f1 r) 6 4)
            (fmt-num (:xgb-emb-auc r) 6 4) (fmt-num (:xgb-emb-f1 r) 6 4)
            (fmt-num (:xgb-q-auc r) 6 4) (fmt-num (:xgb-q-f1 r) 6 4))))

(defn format-xgb-table [rows]
  (let [rule (apply str (repeat 78 "-"))
        hdr  (format "%-18s %6s %6s | %6s %6s | %6s %6s"
                     "dataset" "APO_A" "APO_F1"
                     "XEmb_A" "XEmbF1" "XQ_AUC" "XQ_F1")]
    (str/join "\n" (concat [rule hdr rule] (map fmt-xgb-row rows) [rule]))))

(defn build-summary [db]
  (let [board (q-leaderboard db)]
    {:n-datasets     (count board)
     :leaderboard    board
     :xgb-comparison (q-xgb-comparison db)
     :group-stats    (q-group-stats board)
     :agg-freqs      (q-agg-freqs db)
     :vibe-summary   (q-vibe-summary db)}))

(defn -main [& args]
  (let [db-path  (or (first args)
                     "results/apo_scratch_all/apo_results.sqlite")
        out-path (or (second args)
                     "results/apo_scratch_all/datascript_summary.edn")
        db       (load-datascript-db db-path)
        summary  (build-summary db)]
    (io/make-parents out-path)
    (spit out-path (pr-str summary))
    (println (format-ascii-table (:leaderboard summary)))
    (when (seq (:xgb-comparison summary))
      (println (format-xgb-table (:xgb-comparison summary))))
    (println (str "Groups: " (pr-str (:group-stats summary))))
    (println (str "Aggregators: " (pr-str (:agg-freqs summary))))
    (println (str "Vibe: " (pr-str (:vibe-summary summary))))
    (println (str "[OK] Wrote " out-path))))
