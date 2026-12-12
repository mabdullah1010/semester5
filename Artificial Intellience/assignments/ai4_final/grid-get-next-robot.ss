;; Muhammad Abdullah; Abdul Rehman; Joseph Coombs
;; robot (predator) - minimax w/ alpha-beta + nn build/blast

(define r-max-depth 5)
(define r-local-search-depth 3)

(define r-infinity 1000000)
(define r-minus-infinity -1000000)


;;persistence heatmap
(define r-heatmap '())


(define r-init-heatmap
  (lambda ()

    (set! r-heatmap (make-vector num-col-row))
    (let loop ((y 0))

      (if (< y num-col-row)
          (begin
            (vector-set! r-heatmap y (make-vector num-col-row 0))
            (loop (+ y 1)))))))



(define r-get-heat
  (lambda (pos)
    (if (null? r-heatmap)
        0

        (vector-ref (vector-ref r-heatmap (cadr pos)) (car pos)))))




(define r-add-heat!
  (lambda (pos)
    (if (null? r-heatmap)
        (r-init-heatmap))
    (let* ((x (car pos))
           (y (cadr pos))

           (current (vector-ref (vector-ref r-heatmap y) x)))
      (vector-set! (vector-ref r-heatmap y) x (+ current 1)))))




(define get-next-robot
  (lambda (current-robot)
    (if (null? r-heatmap) (r-init-heatmap))
    (let* ((moves (append (adjacento current-robot) (list current-robot)))


           (best-move current-robot)
           (best-score r-minus-infinity)
           (alpha r-minus-infinity)
           (beta r-infinity))

      (let loop ((m moves) (current-alpha alpha))
        (if (null? m)


            ;;check if nn wants to override move w/ build or blast
            (r-nn-root current-robot best-move)
            (let* ((score (r-minimax (car m) goal r-max-depth current-alpha beta #f))
                   (adjusted-score
                     (if (equal? (car m) current-robot)
                         (- score 30) ;penalize staying put
                         score)))


              (if (> adjusted-score best-score)
                  (begin
                    (set! best-score adjusted-score)
                    (set! best-move (car m))))
              (loop (cdr m) (max current-alpha best-score))))))))




(define r-minimax
  (lambda (r-pos g-pos depth alpha beta is-robot-turn)
    (cond


      ((equal? r-pos g-pos) (+ r-infinity depth))
      ((<= depth 0) (r-evaluate r-pos g-pos))
      (is-robot-turn

       (let loop ((m (append (adjacento r-pos) (list r-pos)))
                  (max-eval r-minus-infinity)
                  (a alpha))

         (if (null? m)
             max-eval
             (let* ((eval (r-minimax (car m) g-pos (- depth 1) a beta #f))
                    (new-max (max max-eval eval))
                    (new-a (max a eval)))


               (if (<= beta new-a)
                   new-max
                   (loop (cdr m) new-max new-a))))))
      (else
       (let loop ((m (if (< (+ (abs (- (car r-pos) (car g-pos)))
                               (abs (- (cadr r-pos) (cadr g-pos)))) 2)
                         (list g-pos)
                         (cons g-pos (adjacento g-pos))))
                  (min-eval r-infinity)
                  (b beta))
         (if (null? m)

             min-eval
             (let* ((eval (r-minimax r-pos (car m) (- depth 1) alpha b #t))
                    (new-min (min min-eval eval))
                    (new-b (min b eval)))
               (if (<= new-b alpha)
                   new-min

                   (loop (cdr m) new-min new-b)))))))))



(define r-local-best-distance
  (lambda (r-pos g-pos depth)

    (let ((here (+ (abs (- (car r-pos) (car g-pos)))
                   (abs (- (cadr r-pos) (cadr g-pos))))))

      (if (or (<= depth 0) (= here 0))
          here
          (let loop ((moves (adjacento r-pos))
                     (best here))
            (if (null? moves)
                best

                (loop (cdr moves)
                      (min best (r-local-best-distance (car moves) g-pos (- depth 1))))))))))


(define r-evaluate
  (lambda (r-pos g-pos)
    (let* ((dist (+ (abs (- (car r-pos) (car g-pos)))
                    (abs (- (cadr r-pos) (cadr g-pos)))))

           (local-dist (r-local-best-distance r-pos g-pos r-local-search-depth))
           (mobility (length (adjacento g-pos)))
           (heat (r-get-heat r-pos)))

      (+ (- 0 (+ (* 10 dist) mobility (* 20 heat)))
         (* 10 (- dist local-dist))))))


;;nn weights for build/blast actions (tuned via grid-train.ss)
;;inputs: dist, open exits, detour gap, heatmap visits
(define r-nn-threshold 0.75)

(define r-blast-w '((0.5 0 0 4 2) (1 -2 0 0 0) (0.3 1.5 0.5)))
(define r-build-w '((3 -5 0 0 0) (1.5 0 -3 0 0) (0 1.5 1)))


;; paste into grid-get-next-robot.ss
(define r-blast-w '((0.66 -0.29 0.86 4.1 3.15) (0.85 -3.74 0.24 0.08 -0.14) (0.82 0.03 1.12)))
(define r-build-w '((3.75 -3.86 1.39 0.17 0.71) (2.58 -0.09 -3.42 0.14 0.87) (1.05 1.91 2.0)))


(define r-blocks (make-vector (* num-col-row num-col-row) #f)) ;rects for built walls

(define r-net
  (lambda (w x)

    (let* ((sum (lambda (n xs) (+ (car n) (apply + (map * (cdr n) xs)))))
           (h1 (- 1.0 (/ 2.0 (+ 1.0 (exp (* 2.0 (sum (car w) x)))))))
           (h2 (- 1.0 (/ 2.0 (+ 1.0 (exp (* 2.0 (sum (cadr w) x))))))))
      (/ 1.0 (+ 1.0 (exp (- (sum (caddr w) (list h1 h2)))))))))

(define r-index (lambda (p) (+ (* (cadr p) num-col-row) (car p))))
(define r-dist (lambda (a b) (+ (abs (- (car a) (car b))) (abs (- (cadr a) (cadr b))))))

;;bfs shortest path, returns #f if blocked
(define r-path-length
  (lambda (a b)

    (let ((seen (make-vector (* num-col-row num-col-row) #f)))
      (vector-set! seen (r-index a) #t)
      (let level ((front (list a)) (d 0))
        (cond
          ((null? front) #f)
          ((member b front) d)
          (else
           (level (fold-left (lambda (next p)
                               (if (vector-ref seen (r-index p))
                                   next
                                   (begin (vector-set! seen (r-index p) #t) (cons p next))))
                             '()
                             (apply append (map adjacento front)))
                  (+ d 1))))))))


(define r-features
  (lambda (tile)
    (let ((d (r-dist tile goal))
          (len (r-path-length tile goal))
          (h (r-get-heat tile)))

      (list (min 1.0 (/ d 10.0))
            (/ (length (adjacento tile)) 4.0)
            (if len (min 1.0 (/ (- len d) 10.0)) 1.0)
            (/ h (+ h 4.0))))))

(define r-blast-targets
  (lambda (pos) (filter (lambda (p) (vector-ref g-blocks (r-index p))) (adjacent pos))))

;;execute build or blast, returns #f if build disconnects map
(define r-act!
  (lambda (action tile pos)
    (if (eq? action 'blast)
        (begin
          (for-each (lambda (p)
                      (send (vector-ref g-blocks (r-index p)) destroy) ;remove rect
                      (vector-set! g-blocks (r-index p) #f)
                      (block-set! p free))
                    (r-blast-targets pos))
          #t)

        (let ((old (block-status tile)))
          (block-set! tile obstacle)
          (if (r-path-length pos goal)
              (let* ((x (+ 2 (* (car tile) size)))
                     (y (+ 2 (* (cadr tile) size)))
                     (sq (create <rectangle> canvas x y (+ x size) (+ y size))))
                     
                (send sq set-fill-color! (make <rgb> 5 5 5))
                (vector-set! r-blocks (r-index tile) sq)
                #t)
              (begin (block-set! tile old) #f))))))

;;pick between minimax move and nn action + stay
(define r-nn-root
  (lambda (current best-move)
    (let* ((options
             (if (<= (r-dist best-move goal) 1) ;dont build/blast if adjacent or capturing
                 '()

                 (append
                   (if (null? (r-blast-targets current))
                       '()

                       (list (list (r-net r-blast-w (r-features current)) 'blast current)))
                   (map (lambda (t) (list (r-net r-build-w (r-features t)) 'build t))
                        (filter (lambda (t) (not (equal? t goal))) (adjacento current))))))
           (best (fold-left (lambda (b o) (if (or (not b) (> (car o) (car b))) o b)) #f options)))


      (if (and best (> (car best) r-nn-threshold) (r-act! (cadr best) (caddr best) current))
          (begin (r-add-heat! current) current)
          (begin (r-add-heat! best-move) best-move)))))