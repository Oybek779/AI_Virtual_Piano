import cv2
import pygame
import mediapipe as mp
import numpy as np

pygame.mixer.init()

sounds={
"Do1":pygame.mixer.Sound("sounds/C.wav"),
"Re":pygame.mixer.Sound("sounds/D.wav"),
"Mi":pygame.mixer.Sound("sounds/E.wav"),
"Fa":pygame.mixer.Sound("sounds/F.wav"),
"Sol":pygame.mixer.Sound("sounds/G.wav"),
"Lya":pygame.mixer.Sound("sounds/A.wav"),
"Si":pygame.mixer.Sound("sounds/B.wav"),
"Do2":pygame.mixer.Sound("sounds/C2.wav"),
}

mpHands=mp.solutions.hands
hands=mpHands.Hands(max_num_hands=2,min_detection_confidence=0.7)
mpDraw=mp.solutions.drawing_utils

cap=cv2.VideoCapture(0)
cap.set(3,1280)
cap.set(4,720)

tips=[20,16,12,8]

pressed=set()

notes=["Do","Re","Mi","Fa","Sol","Lya","Si","Do"]

screen_w=1280
button_w=120
button_h=240
gap=25

total=len(notes)*(button_w+gap)-gap
start_x=(screen_w-total)//2
y=420

buttons=[]

for i,n in enumerate(notes):
    x=start_x+i*(button_w+gap)
    buttons.append((x,y,x+button_w,y+button_h,n,i))


def draw_rounded(img,x1,y1,x2,y2,color,thickness=1,radius=14):

    cv2.line(img,(x1+radius,y1),(x2-radius,y1),color,thickness)
    cv2.line(img,(x2,y1+radius),(x2,y2-radius),color,thickness)
    cv2.line(img,(x2-radius,y2),(x1+radius,y2),color,thickness)
    cv2.line(img,(x1,y2-radius),(x1,y1+radius),color,thickness)

    cv2.ellipse(img,(x1+radius,y1+radius),(radius,radius),180,0,90,color,thickness)
    cv2.ellipse(img,(x2-radius,y1+radius),(radius,radius),270,0,90,color,thickness)
    cv2.ellipse(img,(x2-radius,y2-radius),(radius,radius),0,0,90,color,thickness)
    cv2.ellipse(img,(x1+radius,y2-radius),(radius,radius),90,0,90,color,thickness)


def draw_glow(img,x1,y1,x2,y2,color):

    glow=np.zeros_like(img)

    for i in range(30,0,-2):
        draw_rounded(glow,x1-i,y1-i,x2+i,y2+i,color,1)

    glow=cv2.GaussianBlur(glow,(41,41),0)

    img[:]=cv2.add(img,glow)


while True:

    ret,frame=cap.read()
    frame=cv2.flip(frame,1)

    canvas=np.zeros_like(frame)

    rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
    results=hands.process(rgb)

    for (x1,y1,x2,y2,note,index) in buttons:

        active=index in pressed

        cx=(x1+x2)//2
        cy=(y1+y2)//2

        w=x2-x1
        h=y2-y1

        if active:

            scale=0.92
            w=int(w*scale)
            h=int(h*scale)

            x1=cx-w//2
            y1=cy-h//2
            x2=cx+w//2
            y2=cy+h//2

            draw_glow(canvas,x1,y1,x2,y2,(255,160,0))

            cv2.rectangle(canvas,(x1,y1),(x2,y2),(255,220,0),-1)

            draw_rounded(canvas,x1,y1,x2,y2,(180,0,0),1)

            text_color=(255,255,255)

        else:

            draw_rounded(canvas,x1,y1,x2,y2,(180,0,0),1)

            text_color=(255,255,0)

        text_x=x1+(x2-x1)//2-25
        text_y=y1+(y2-y1)//2+10

        cv2.putText(
            canvas,
            note,
            (text_x,text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            text_color,
            2
        )

    if results.multi_hand_landmarks:

        for idx,hand in enumerate(results.multi_hand_landmarks):

            label=results.multi_handedness[idx].classification[0].label

            h_img,w_img,_=canvas.shape

            xs=[]
            ys=[]

            for lm in hand.landmark:
                xs.append(int(lm.x*w_img))
                ys.append(int(lm.y*h_img))

            xmin,xmax=min(xs),max(xs)
            ymin,ymax=min(ys),max(ys)

            canvas[ymin-20:ymax+20,xmin-20:xmax+20]=frame[ymin-20:ymax+20,xmin-20:xmax+20]

            mpDraw.draw_landmarks(canvas,hand,mpHands.HAND_CONNECTIONS)

            for i,tip in enumerate(tips):

                x=int(hand.landmark[tip].x*w_img)
                y=int(hand.landmark[tip].y*h_img)

                base=tip-2
                base_y=int(hand.landmark[base].y*h_img)

                if y>base_y+3:

                    if label=="Left":
                        mapping=[0,1,2,3]
                    else:
                        mapping=[7,6,5,4]

                    note_index=mapping[i]

                    if note_index not in pressed:

                        pressed.add(note_index)

                        key=list(sounds.keys())[note_index]

                        sounds[key].play()

                else:

                    if label=="Left":
                        mapping=[0,1,2,3]
                    else:
                        mapping=[7,6,5,4]

                    note_index=mapping[i]

                    if note_index in pressed:
                        pressed.remove(note_index)

    cv2.imshow("Air Piano",canvas)

    if cv2.waitKey(1)==27:
        break

cap.release()
cv2.destroyAllWindows()