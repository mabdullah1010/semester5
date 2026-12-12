;; grid-train.ss - tune nn weights via headless games (run w/ plain scheme, not swl)
;; alternates nudging robot (odd gens) and goal (even gens), keeps improvements


(define train-generations 100)
(define train-games 4) ;boards per eval
(define train-turn-limit 150)
(define train-step 0.4) ;max weight delta per nudge


(define train-action-bonus 2) ;turn credit per build/blast

;;stub out swl drawing calls for headless mode
(define-syntax send (syntax-rules () ((_ obj msg arg ...) #t)))
(define create (lambda args 'square))
(define make (lambda args 'color))
(define <rgb> 'rgb)
(define <rectangle> 'rectangle)
(define canvas 'canvas)
(define draw-moved-robotx (lambda (p) #t))
(define draw-moved-goalx (lambda (p) #t))
(define train-print display)
(define train-turns 0)
(define display (lambda (x) (if (number? x) (set! train-turns x)))) ;capture turn counter from grid-chase
(define newline (lambda () #t))


(define num-col-row 30)
(define pause-num 0)
(define size (floor (/ 700 num-col-row)))
(define obstacle-density 10)
(define grid #f)
(load "grid-make.ss")
(load "grid-new.ss")
(load "grid-get-next-goal.ss")
(load "grid-get-next-robot.ss")
(load "grid-chase.ss")

(define train-r-acts 0)
(define train-g-acts 0)

(let ((r-act r-act!) (g-act g-act!))

  (set! r-act! (lambda (a t p) (let ((ok (r-act a t p))) (if ok (set! train-r-acts (+ train-r-acts 1))) ok)))
  (set! g-act! (lambda (a t p) (let ((ok (g-act a t p))) (if ok (set! train-g-acts (+ train-g-acts 1))) ok))))


;;run 1 game on seed -> (turns robot-acts goal-acts)
(define train-play
  (lambda (seed)
    (random-seed seed)

    (set! grid (convert-grid (make-grid num-col-row)))
    (set! r-heatmap '())
    (set! g-heatmap '())

    (set! r-blocks (make-vector (* num-col-row num-col-row) #f))
    (set! g-blocks (make-vector (* num-col-row num-col-row) #f))
    (set! train-r-acts 0)
    (set! train-g-acts 0)

    (set-goal grid)
    (set-start grid)

    (search grid train-turn-limit)
    (list (if (equal? robot goal)
              train-turns
              (+ train-turn-limit (g-manhattan robot goal))) ;add remaining dist if uncaught
          train-r-acts
          train-g-acts)))



;;total cost over gen boards (lower = better)
(define train-cost

  (lambda (robot-side? gen)
    (let loop ((k 0) (cost 0))
      (if (= k train-games)
          cost


          (let* ((r (train-play (+ (* gen 100) k 1)))
                 (turns (car r)))
            (loop (+ k 1)
                  (+ cost (if robot-side?
                              (- turns (* train-action-bonus (cadr r))) ;robot wants fast catch
                              (- (- turns) (* train-action-bonus (caddr r))))))))))) ;goal wants survival


(define train-nudge
  (lambda (w step)
  
    (if (pair? w)

        (map (lambda (x) (train-nudge x step)) w)
        (+ w (* step (- (random 2.0) 1.0))))))

(define train-round
  (lambda (w)
    (if (pair? w) (map train-round w) (/ (round (* 100 w)) 100.0))))

(do ((gen 1 (+ gen 1))) ((> gen train-generations))
  (let* ((robot-side? (odd? gen))
         (current-step (* train-step (- 1.0 (* 0.75 (/ gen train-generations)))))
         (old (if robot-side? (list r-blast-w r-build-w) (list g-blast-w g-build-w)))
         (set-weights! (lambda (ws)
                         (if robot-side?
                             (begin (set! r-blast-w (car ws)) (set! r-build-w (cadr ws)))
                             (begin (set! g-blast-w (car ws)) (set! g-build-w (cadr ws))))))
         (old-cost (train-cost robot-side? gen))
         (new (begin (random-seed (+ 7919 gen)) (train-nudge old current-step))))
    (set-weights! new)
    (let ((new-cost (train-cost robot-side? gen)))
      (if (> new-cost old-cost) (set-weights! old)) ;revert if worse
      (train-print (list 'gen gen (if robot-side? 'robot 'goal) 'old old-cost 'new new-cost
                         (if (> new-cost old-cost) 'rejected 'kept)))
      (train-print "\n"))))



(train-print "\n;; paste into grid-get-next-robot.ss\n")
(for-each (lambda (name w) (train-print (list 'define name (list 'quote (train-round w)))) (train-print "\n"))
          '(r-blast-w r-build-w) (list r-blast-w r-build-w))


(train-print ";; paste into grid-get-next-goal.ss\n")
(for-each (lambda (name w) (train-print (list 'define name (list 'quote (train-round w)))) (train-print "\n"))
          '(g-blast-w g-build-w) (list g-blast-w g-build-w))