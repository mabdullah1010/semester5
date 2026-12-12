;; Muhammad Abdullah; Abdul Rehman; Joseph Coombs
;; goal (prey) - minimax w/ alpha-beta + nn build/blast

(define g-max-depth 5)
(define g-local-search-depth 3)

(define g-infinity 1000000)
(define g-minus-infinity -1000000)


(define g-heatmap '())

(define g-init-heatmap
  (lambda ()
    (set! g-heatmap (make-vector num-col-row))
    (let loop ((y 0))
      (if (< y num-col-row)
          (begin
            (vector-set! g-heatmap y (make-vector num-col-row 0))
            (loop (+ y 1)))))))

(define g-get-heat
  (lambda (pos)
    (if (null? g-heatmap)
        0

        (vector-ref (vector-ref g-heatmap (cadr pos)) (car pos)))))


(define g-add-heat!
  (lambda (pos)

    (if (null? g-heatmap)
        (g-init-heatmap))

    (let* ((x (car pos))
           (y (cadr pos))
           (current (vector-ref (vector-ref g-heatmap y) x)))
      (vector-set! (vector-ref g-heatmap y) x (+ current 1)))))

(define g-manhattan
  (lambda (p1 p2)

    (+ (abs (- (car p1) (car p2)))
       (abs (- (cadr p1) (cadr p2))))))


;;called by get-next-goal in grid-chase.ss
(define get-next-goal
  (lambda (current-goal)

    (if (null? g-heatmap) (g-init-heatmap))

    (let* ((moves (append (adjacento current-goal) (list current-goal)))
           (best-move current-goal)
           (best-score g-minus-infinity)
           (alpha g-minus-infinity)
           (beta g-infinity))

      (let loop ((m moves) (current-alpha alpha))
        (if (null? m)

            ;;check if nn swaps move for build or blast
            (g-nn-root current-goal best-move)
            (let* ((score (g-minimax robot (car m) g-max-depth current-alpha beta #f))
                   (adjusted-score

                     (if (equal? (car m) current-goal)
                         (- score 30) ;penalize staying still
                         score)))
              (if (> adjusted-score best-score)
                  (begin
                    (set! best-score adjusted-score)
                    (set! best-move (car m))))
              (loop (cdr m) (max current-alpha best-score))))))))


(define g-minimax
  (lambda (r-pos g-pos depth alpha beta is-goal-turn)
    (cond

      ;;prefer delaying capture over immediate capture
      ((equal? r-pos g-pos) (- g-minus-infinity depth))
      ((<= depth 0) (g-evaluate r-pos g-pos))
      (is-goal-turn

       (let loop ((m (if (< (g-manhattan r-pos g-pos) 2)
                         (list g-pos) ;freeze if predator is 1 step away
                         (append (adjacento g-pos) (list g-pos))))
                  (max-eval g-minus-infinity)
                  (a alpha))
         (if (null? m)
             max-eval

             (let* ((eval (g-minimax r-pos (car m) (- depth 1) a beta #f))
                    (new-max (max max-eval eval))
                    (new-a (max a eval)))
               (if (<= beta new-a)
                   new-max
                   (loop (cdr m) new-max new-a))))))
      (else
       (let loop ((m (append (adjacento r-pos) (list r-pos)))
                  (min-eval g-infinity)
                  (b beta))
         (if (null? m)
             min-eval

             (let* ((eval (g-minimax (car m) g-pos (- depth 1) alpha b #t))
                    (new-min (min min-eval eval))
                    (new-b (min b eval)))
               (if (<= new-b alpha)
                   new-min
                   (loop (cdr m) new-min new-b)))))))))

;;farthest manhattan dist prey can reach within local-search-depth
(define g-local-max-distance
  (lambda (r-pos g-pos depth)
    (let ((here (g-manhattan r-pos g-pos)))
      (if (or (<= depth 0) (= here 0))
          here

          (let loop ((moves (adjacento g-pos))
                     (best here))
            (if (null? moves)
                best
                (loop (cdr moves)
                      (max best (g-local-max-distance r-pos (car moves) (- depth 1))))))))))


(define g-evaluate
  (lambda (r-pos g-pos)

    (let* ((dist (g-manhattan r-pos g-pos))
           (local-dist (g-local-max-distance r-pos g-pos g-local-search-depth))
           (g-mobility (length (adjacento g-pos)))
           (r-mobility (length (adjacento r-pos)))
           (heat (g-get-heat g-pos))


           (dead-end-penalty (if (<= g-mobility 1) 60 0))) ;avoid trapping self in dead ends
      (- (+ (* 12 dist)
            (* 10 (- local-dist dist))
            (* 18 g-mobility))
         (+ (* 3 r-mobility)
            (* 15 heat)

            dead-end-penalty)))))


;;nn weights for build/blast actions (tuned via grid-train.ss)
;;inputs: dist, open exits, detour gap, heatmap visits
(define g-nn-threshold 0.75)
(define g-blast-w '((2 0 -6 0 0) (-2 5 0 0 0) (1.8 0.5 1.0)))
(define g-build-w '((-2 5 0 0 0) (1.5 0 -3 0 0) (0 1.5 1)))
(define g-blocks (make-vector (* num-col-row num-col-row) #f)) ;rects for built walls

;; paste into grid-get-next-goal.ss
(define g-blast-w '((2.34 0.31 -5.06 0.54 0.32) (-2.3 4.54 -1.14 0.35 0.49) (1.6 -0.13 0.19)))
(define g-build-w '((-1.19 4.38 -0.61 -0.28 -0.45) (1.33 -0.49 -2.58 1.0 0.68) (0.68 1.38 0.87)))


(define g-net
  (lambda (w x)

    (let* ((sum (lambda (n xs) (+ (car n) (apply + (map * (cdr n) xs)))))
           (h1 (- 1.0 (/ 2.0 (+ 1.0 (exp (* 2.0 (sum (car w) x)))))))
           (h2 (- 1.0 (/ 2.0 (+ 1.0 (exp (* 2.0 (sum (cadr w) x))))))))
      (/ 1.0 (+ 1.0 (exp (- (sum (caddr w) (list h1 h2)))))))))

(define g-index (lambda (p) (+ (* (cadr p) num-col-row) (car p))))
(define g-dist (lambda (a b) (+ (abs (- (car a) (car b))) (abs (- (cadr a) (cadr b))))))


;;bfs shortest path, returns #f if blocked
(define g-path-length
  (lambda (a b)

    (let ((seen (make-vector (* num-col-row num-col-row) #f)))
      (vector-set! seen (g-index a) #t)
      (let level ((front (list a)) (d 0))
        (cond
          ((null? front) #f)
          ((member b front) d)
          (else

           (level (fold-left (lambda (next p)
                               (if (vector-ref seen (g-index p))
                                   next
                                   (begin (vector-set! seen (g-index p) #t) (cons p next))))
                             '()
                             (apply append (map adjacento front)))
                  (+ d 1))))))))


(define g-features
  (lambda (tile)
    (let ((d (g-dist tile robot))
          (len (g-path-length tile robot))
          (h (g-get-heat tile)))

      (list (min 1.0 (/ d 10.0))
            (/ (length (adjacento tile)) 4.0)
            (if len (min 1.0 (/ (- len d) 10.0)) 1.0)
            (/ h (+ h 4.0))))))

(define g-blast-targets
  (lambda (pos) (filter (lambda (p) (vector-ref r-blocks (r-index p))) (adjacent pos))))

;;execute build or blast, returns #f if build disconnects map
(define g-act!
  (lambda (action tile pos)
    (if (eq? action 'blast)
        (begin

          (for-each (lambda (p)
                      (send (vector-ref r-blocks (r-index p)) destroy) ;remove rect
                      (vector-set! r-blocks (r-index p) #f)
                      (block-set! p free))
                    (g-blast-targets pos))
          #t)
        (let ((old (block-status tile)))
          (block-set! tile obstacle)
          (if (g-path-length pos robot)

              (let* ((x (+ 2 (* (car tile) size)))
                     (y (+ 2 (* (cadr tile) size)))
                     (sq (create <rectangle> canvas x y (+ x size) (+ y size))))


                (send sq set-fill-color! (make <rgb> 5 5 5))
                (vector-set! g-blocks (g-index tile) sq)
                #t)
              (begin (block-set! tile old) #f))))))

;;pick between minimax move and nn action + stay
(define g-nn-root
  (lambda (current best-move)
    (let* ((options
             (if (<= (g-dist current robot) 2) ;avoid freezing if robot is 2 steps away
                 '()
                 (append
                   (if (null? (g-blast-targets current))
                       '()
                       (list (list (g-net g-blast-w (g-features current)) 'blast current)))
                   (map (lambda (t) (list (g-net g-build-w (g-features t)) 'build t))


                        (filter (lambda (t) (not (equal? t robot))) (adjacento current))))))

           (best (fold-left (lambda (b o) (if (or (not b) (> (car o) (car b))) o b)) #f options)))

      (if (and best (> (car best) g-nn-threshold) (g-act! (cadr best) (caddr best) current))
          (begin (g-add-heat! current) current)
          (begin (g-add-heat! best-move) best-move)))))