/**
 * ESP32 Behavior Classifier - Exemplo de Inferencia
 *
 * Este codigo demonstra como usar o modelo Edge Impulse para
 * classificar comportamentos em 3 categorias:
 * - safe: comportamento normal
 * - warning: confusao leve, esquecimento
 * - critical: comportamento perigoso
 *
 * Para ESP32 com Arduino Framework
 */

// Edge Impulse SDK
#include "edge-impulse-sdk/classifier/ei_run_classifier.h"
#include "model-parameters/model_metadata.h"

// Tamanho do input (50 valores - sequencia de indices de palavras)
#define INPUT_SIZE EI_CLASSIFIER_NN_INPUT_FRAME_SIZE  // 50

// ============================================================================
// VOCABULARIO COMPLETO (extraido de word_index.pkl - 1100 palavras)
// ============================================================================
const char* vocabulary[] = {
    "",  // 0 = padding/unknown
    "i",  // 1
    "don�t",  // 2
    "my",  // 3
    "a",  // 4
    "the",  // 5
    "need",  // 6
    "to",  // 7
    "is",  // 8
    "i'm",  // 9
    "feel",  // 10
    "but",  // 11
    "for",  // 12
    "are",  // 13
    "want",  // 14
    "you",  // 15
    "it�s",  // 16
    "me",  // 17
    "of",  // 18
    "can",  // 19
    "this",  // 20
    "in",  // 21
    "day.",  // 22
    "know",  // 23
    "all",  // 24
    "today.",  // 25
    "take",  // 26
    "just",  // 27
    "so",  // 28
    "everything",  // 29
    "help",  // 30
    "have",  // 31
    "going",  // 32
    "where",  // 33
    "get",  // 34
    "stay",  // 35
    "really",  // 36
    "who",  // 37
    "leave",  // 38
    "still",  // 39
    "you?",  // 40
    "fine.",  // 41
    "bed",  // 42
    "like",  // 43
    "good",  // 44
    "might",  // 45
    "medicine.",  // 46
    "out",  // 47
    "outside",  // 48
    "walk,",  // 49
    "jacket.",  // 50
    "alone!",  // 51
    "house!",  // 52
    "stove",  // 53
    "on,",  // 54
    "crossing",  // 55
    "street.",  // 56
    "tired,",  // 57
    "am.",  // 58
    "fine,",  // 59
    "insulin",  // 60
    "cold,",  // 61
    "wear",  // 62
    "coat.",  // 63
    "caregiver,",  // 64
    "handle",  // 65
    "myself.",  // 66
    "was",  // 67
    "what",  // 68
    "your",  // 69
    "enjoy",  // 70
    "we",  // 71
    "love",  // 72
    "with",  // 73
    "that",  // 74
    "you.",  // 75
    "be",  // 76
    "it",  // 77
    "time",  // 78
    "too",  // 79
    "me.",  // 80
    "some",  // 81
    "how",  // 82
    "do",  // 83
    "not",  // 84
    "did",  // 85
    "nice",  // 86
    "you're",  // 87
    "every",  // 88
    "when",  // 89
    "i'll",  // 90
    "i'd",  // 91
    "don't",  // 92
    "on",  // 93
    "things",  // 94
    "i've",  // 95
    "had",  // 96
    "great",  // 97
    "and",  // 98
    "used",  // 99
    "see",  // 100
    "here.",  // 101
    "life",  // 102
    "day",  // 103
    "been",  // 104
    "as",  // 105
    "about",  // 106
    "always",  // 107
    "can't",  // 108
    "up",  // 109
    "today?",  // 110
    "thanks",  // 111
    "thank",  // 112
    "let's",  // 113
    "eat",  // 114
    "wonderful.",  // 115
    "at",  // 116
    "never",  // 117
    "beautiful.",  // 118
    "more",  // 119
    "tell",  // 120
    "remember",  // 121
    "should",  // 122
    "or",  // 123
    "could",  // 124
    "make",  // 125
    "that.",  // 126
    "right",  // 127
    "many",  // 128
    "something",  // 129
    "keep",  // 130
    "thought",  // 131
    "feeling",  // 132
    "sit",  // 133
    "well",  // 134
    "perfect",  // 135
    "would",  // 136
    "very",  // 137
    "well.",  // 138
    "let",  // 139
    "music",  // 140
    "good.",  // 141
    "appreciate",  // 142
    "read",  // 143
    "family",  // 144
    "has",  // 145
    "think",  // 146
    "together.",  // 147
    "better",  // 148
    "isn't",  // 149
    "things.",  // 150
    "now.",  // 151
    "again.",  // 152
    "looking",  // 153
    "what's",  // 154
    "new",  // 155
    "morning.",  // 156
    "you!",  // 157
    "forward",  // 158
    "doing",  // 159
    "tastes",  // 160
    "water",  // 161
    "meal.",  // 162
    "reminds",  // 163
    "home.",  // 164
    "no",  // 165
    "that's",  // 166
    "fresh",  // 167
    "makes",  // 168
    "watching",  // 169
    "rest",  // 170
    "best.",  // 171
    "everything.",  // 172
    "story.",  // 173
    "small",  // 174
    "it.",  // 175
    "everyone",  // 176
    "nature",  // 177
    "matter.",  // 178
    "these",  // 179
    "long",  // 180
    "look",  // 181
    "down.",  // 182
    "come",  // 183
    "please?",  // 184
    "from",  // 185
    "were",  // 186
    "important.",  // 187
    "didn't",  // 188
    "after",  // 189
    "time.",  // 190
    "lunch?",  // 191
    "breakfast.",  // 192
    "they",  // 193
    "hope",  // 194
    "looks",  // 195
    "turn",  // 196
    "quite",  // 197
    "book.",  // 198
    "little",  // 199
    "than",  // 200
    "often.",  // 201
    "forgot",  // 202
    "track",  // 203
    "which",  // 204
    "by",  // 205
    "having",  // 206
    "here",  // 207
    "it's",  // 208
    "place",  // 209
    "sometimes.",  // 210
    "beautiful",  // 211
    "it?",  // 212
    "afternoon,",  // 213
    "wonderful",  // 214
    "visiting",  // 215
    "sleep",  // 216
    "seeing",  // 217
    "today!",  // 218
    "flowers",  // 219
    "year.",  // 220
    "outside.",  // 221
    "perfect.",  // 222
    "may",  // 223
    "portion",  // 224
    "wonderful!",  // 225
    "ready",  // 226
    "cooking",  // 227
    "big",  // 228
    "thanks.",  // 229
    "like.",  // 230
    "restaurant",  // 231
    "watch",  // 232
    "tv",  // 233
    "news?",  // 234
    "music.",  // 235
    "relaxing.",  // 236
    "games.",  // 237
    "anything?",  // 238
    "nice.",  // 239
    "early",  // 240
    "comfortable.",  // 241
    "interesting",  // 242
    "takes",  // 243
    "grateful",  // 244
    "lucky",  // 245
    "lot.",  // 246
    "played",  // 247
    "fiction",  // 248
    "pleasant",  // 249
    "warm",  // 250
    "rain",  // 251
    "cup",  // 252
    "much.",  // 253
    "hungry.",  // 254
    "listen",  // 255
    "puzzles.",  // 256
    "short",  // 257
    "peaceful.",  // 258
    "chair.",  // 259
    "children.",  // 260
    "learn",  // 261
    "too.",  // 262
    "change.",  // 263
    "memories.",  // 264
    "kind",  // 265
    "yourself",  // 266
    "years.",  // 267
    "loved",  // 268
    "old",  // 269
    "prefer",  // 270
    "interesting.",  // 271
    "traveled",  // 272
    "its",  // 273
    "world",  // 274
    "best",  // 275
    "learned",  // 276
    "comes",  // 277
    "stop",  // 278
    "lost",  // 279
    "sure",  // 280
    "morning",  // 281
    "this.",  // 282
    "now?",  // 283
    "up.",  // 284
    "go",  // 285
    "days.",  // 286
    "talking",  // 287
    "days",  // 288
    "lose",  // 289
    "anything",  // 290
    "mind",  // 291
    "miss",  // 292
    "if",  // 293
    "took",  // 294
    "supposed",  // 295
    "already",  // 296
    "appointment",  // 297
    "put",  // 298
    "name.",  // 299
    "names",  // 300
    "remind",  // 301
    "times",  // 302
    "change",  // 303
    "food?",  // 304
    "week?",  // 305
    "we're",  // 306
    "in.",  // 307
    "dinner",  // 308
    "weekend?",  // 309
    "seen",  // 310
    "reading",  // 311
    "favorite",  // 312
    "set",  // 313
    "watch.",  // 314
    "here!",  // 315
    "system.",  // 316
    "an",  // 317
    "there",  // 318
    "do?",  // 319
    "day?",  // 320
    "tomorrow.",  // 321
    "room",  // 322
    "way.",  // 323
    "show",  // 324
    "learning",  // 325
    "moment.",  // 326
    "bit.",  // 327
    "back",  // 328
    "tired",  // 329
    "me?",  // 330
    "later.",  // 331
    "tomorrow",  // 332
    "place.",  // 333
    "organized.",  // 334
    "each",  // 335
    "people",  // 336
    "daughter",  // 337
    "on.",  // 338
    "already?",  // 339
    "pills.",  // 340
    "pill",  // 341
    "schedule.",  // 342
    "confused",  // 343
    "pills?",  // 344
    "find",  // 345
    "doctor's",  // 346
    "someone",  // 347
    "give",  // 348
    "here?",  // 349
    "yesterday?",  // 350
    "trouble",  // 351
    "down",  // 352
    "forgetting",  // 353
    "write",  // 354
    "name",  // 355
    "again?",  // 356
    "remember.",  // 357
    "about?",  // 358
    "say",  // 359
    "thought.",  // 360
    "morning,",  // 361
    "hello,",  // 362
    "hi",  // 363
    "there,",  // 364
    "been?",  // 365
    "evening,",  // 366
    "hey,",  // 367
    "how's",  // 368
    "going?",  // 369
    "meet",  // 370
    "pleased",  // 371
    "welcome!",  // 372
    "glad",  // 373
    "came.",  // 374
    "surprise!",  // 375
    "hello",  // 376
    "dear,",  // 377
    "everyone!",  // 378
    "day!",  // 379
    "tomorrow!",  // 380
    "care,",  // 381
    "goodbye!",  // 382
    "afternoon!",  // 383
    "evening!",  // 384
    "tonight!",  // 385
    "stopping",  // 386
    "by.",  // 387
    "chat",  // 388
    "brings",  // 389
    "alright?",  // 390
    "okay",  // 391
    "lovely",  // 392
    "weather",  // 393
    "having.",  // 394
    "outside,",  // 395
    "chilly",  // 396
    "weather.",  // 397
    "stops",  // 398
    "soon.",  // 399
    "such",  // 400
    "sunny",  // 401
    "morning!",  // 402
    "blooming",  // 403
    "nicely.",  // 404
    "birds",  // 405
    "singing",  // 406
    "peaceful",  // 407
    "spring",  // 408
    "finally",  // 409
    "trees",  // 410
    "breeze",  // 411
    "temperature",  // 412
    "season.",  // 413
    "garden",  // 414
    "lovely.",  // 415
    "hungry,",  // 416
    "food",  // 417
    "delicious!",  // 418
    "tea?",  // 419
    "coffee.",  // 420
    "breakfast",  // 421
    "soup",  // 422
    "bread",  // 423
    "tasty.",  // 424
    "enjoyed",  // 425
    "dinner.",  // 426
    "seconds",  // 427
    "dessert",  // 428
    "amazing!",  // 429
    "thirsty,",  // 430
    "juice?",  // 431
    "lunch",  // 432
    "together!",  // 433
    "shall",  // 434
    "breakfast!",  // 435
    "menu",  // 436
    "dish",  // 437
    "vegetables",  // 438
    "cooked",  // 439
    "chicken",  // 440
    "tender.",  // 441
    "meal,",  // 442
    "full,",  // 443
    "plenty.",  // 444
    "milk?",  // 445
    "cake",  // 446
    "recipe.",  // 447
    "made",  // 448
    "delicious",  // 449
    "compliments",  // 450
    "chef!",  // 451
    "smells",  // 452
    "soon?",  // 453
    "sandwich",  // 454
    "seasoned.",  // 455
    "salad",  // 456
    "fresh.",  // 457
    "fruit",  // 458
    "sweet.",  // 459
    "toast?",  // 460
    "butter",  // 461
    "please.",  // 462
    "pasta",  // 463
    "delicious.",  // 464
    "potatoes",  // 465
    "done.",  // 466
    "flavor.",  // 467
    "table?",  // 468
    "dishes.",  // 469
    "wash",  // 470
    "eat.",  // 471
    "cook!",  // 472
    "mother",  // 473
    "haven't",  // 474
    "years!",  // 475
    "treat,",  // 476
    "hungry",  // 477
    "maybe",  // 478
    "light",  // 479
    "snack.",  // 480
    "now,",  // 481
    "saving",  // 482
    "dessert!",  // 483
    "hit",  // 484
    "spot.",  // 485
    "satisfying",  // 486
    "eating.",  // 487
    "exactly",  // 488
    "needed.",  // 489
    "timing",  // 490
    "lunch.",  // 491
    "getting",  // 492
    "fills",  // 493
    "size.",  // 494
    "much,",  // 495
    "little.",  // 496
    "cooking.",  // 497
    "thinking",  // 498
    "comfort",  // 499
    "food.",  // 500
    "sunday",  // 501
    "dinners.",  // 502
    "recipe?",  // 503
    "homemade.",  // 504
    "food!",  // 505
    "open",  // 506
    "restaurant!",  // 507
    "quality.",  // 508
    "show.",  // 509
    "television",  // 510
    "tonight?",  // 511
    "program.",  // 512
    "movie.",  // 513
    "before.",  // 514
    "channel.",  // 515
    "on?",  // 516
    "song!",  // 517
    "volume?",  // 518
    "channel?",  // 519
    "walk.",  // 520
    "walk",  // 521
    "air.",  // 522
    "walking",  // 523
    "garden.",  // 524
    "park",  // 525
    "porch?",  // 526
    "birds.",  // 527
    "plants.",  // 528
    "attention.",  // 529
    "newspaper.",  // 530
    "today's",  // 531
    "paper?",  // 532
    "crossword",  // 533
    "play",  // 534
    "cards?",  // 535
    "board",  // 536
    "puzzle",  // 537
    "working",  // 538
    "knitting.",  // 539
    "hands",  // 540
    "busy.",  // 541
    "useful.",  // 542
    "fold",  // 543
    "laundry.",  // 544
    "organizing.",  // 545
    "afternoon",  // 546
    "nap.",  // 547
    "sleepy.",  // 548
    "lie",  // 549
    "eyes.",  // 550
    "break",  // 551
    "goodnight,",  // 552
    "sleep.",  // 553
    "tonight.",  // 554
    "rest.",  // 555
    "early.",  // 556
    "sweet",  // 557
    "dreams",  // 558
    "everyone.",  // 559
    "beauty",  // 560
    "sleep!",  // 561
    "wake",  // 562
    "usually.",  // 563
    "bird.",  // 564
    "mornings",  // 565
    "evenings",  // 566
    "quiet",  // 567
    "calm",  // 568
    "happy.",  // 569
    "content",  // 570
    "spot",  // 571
    "sit.",  // 572
    "view",  // 573
    "lighting",  // 574
    "bright,",  // 575
    "dark.",  // 576
    "temperature.",  // 577
    "comfortable,",  // 578
    "complaints",  // 579
    "happy",  // 580
    "healthy.",  // 581
    "to?",  // 582
    "any",  // 583
    "family?",  // 584
    "grandchildren?",  // 585
    "work?",  // 586
    "sounds",  // 587
    "interesting!",  // 588
    "hear",  // 589
    "fascinating!",  // 590
    "really?",  // 591
    "that!",  // 592
    "sense.",  // 593
    "understand",  // 594
    "mean.",  // 595
    "point!",  // 596
    "agree",  // 597
    "absolutely",  // 598
    "right.",  // 599
    "idea!",  // 600
    "perspective.",  // 601
    "wise.",  // 602
    "sharing",  // 603
    "thoughts.",  // 604
    "helpful",  // 605
    "know.",  // 606
    "advice,",  // 607
    "you've",  // 608
    "given",  // 609
    "about.",  // 610
    "something.",  // 611
    "when...",  // 612
    "years",  // 613
    "ago,",  // 614
    "to...",  // 615
    "day...",  // 616
    "younger...",  // 617
    "forget...",  // 618
    "back!",  // 619
    "those",  // 620
    "changed.",  // 621
    "different",  // 622
    "lived",  // 623
    "life.",  // 624
    "experiences.",  // 625
    "blessed.",  // 626
    "regrets.",  // 627
    "gift.",  // 628
    "making",  // 629
    "most",  // 630
    "living",  // 631
    "complain.",  // 632
    "worse!",  // 633
    "surrounded",  // 634
    "people.",  // 635
    "support",  // 636
    "care",  // 637
    "looked",  // 638
    "after.",  // 639
    "kind.",  // 640
    "help.",  // 641
    "without",  // 642
    "easier.",  // 643
    "person.",  // 644
    "brighten",  // 645
    "visits",  // 646
    "mean",  // 647
    "welcome",  // 648
    "mi",  // 649
    "casa",  // 650
    "es",  // 651
    "su",  // 652
    "casa!",  // 653
    "down?",  // 654
    "please,",  // 655
    "rush,",  // 656
    "company.",  // 657
    "gardening.",  // 658
    "sports.",  // 659
    "football",  // 660
    "favorite.",  // 661
    "baseball",  // 662
    "tennis",  // 663
    "exciting",  // 664
    "athletic",  // 665
    "once.",  // 666
    "golf",  // 667
    "swimming",  // 668
    "sport.",  // 669
    "dance!",  // 670
    "important",  // 671
    "piano.",  // 672
    "sang",  // 673
    "choir.",  // 674
    "classical",  // 675
    "jazz",  // 676
    "songs",  // 677
    "to.",  // 678
    "band",  // 679
    "era.",  // 680
    "frank",  // 681
    "sinatra",  // 682
    "best!",  // 683
    "saw",  // 684
    "concerts.",  // 685
    "live",  // 686
    "special.",  // 687
    "collected",  // 688
    "stamps.",  // 689
    "coin",  // 690
    "collection.",  // 691
    "photography.",  // 692
    "paint.",  // 693
    "art",  // 694
    "museums.",  // 695
    "history",  // 696
    "fascinates",  // 697
    "passion.",  // 698
    "thousands",  // 699
    "books.",  // 700
    "mysteries.",  // 701
    "romance",  // 702
    "novels",  // 703
    "historical",  // 704
    "biographies",  // 705
    "teach",  // 706
    "adventure",  // 707
    "stories.",  // 708
    "science",  // 709
    "imaginative.",  // 710
    "poetry",  // 711
    "moving.",  // 712
    "newspaper",  // 713
    "daily.",  // 714
    "magazines",  // 715
    "informative.",  // 716
    "shows.",  // 717
    "documentaries",  // 718
    "great.",  // 719
    "animal",  // 720
    "programs.",  // 721
    "travel",  // 722
    "shows",  // 723
    "inspiring.",  // 724
    "places.",  // 725
    "younger.",  // 726
    "europe",  // 727
    "beaches.",  // 728
    "mountains",  // 729
    "majestic.",  // 730
    "cities",  // 731
    "exciting.",  // 732
    "towns",  // 733
    "charm.",  // 734
    "countryside.",  // 735
    "ocean.",  // 736
    "lakes",  // 737
    "serene.",  // 738
    "rivers",  // 739
    "calming.",  // 740
    "sunsets.",  // 741
    "sunrises",  // 742
    "magical.",  // 743
    "stars",  // 744
    "night",  // 745
    "amazing.",  // 746
    "moon",  // 747
    "cloudy",  // 748
    "soothing.",  // 749
    "snow",  // 750
    "pretty.",  // 751
    "seasons.",  // 752
    "beauty.",  // 753
    "must",  // 754
    "protect",  // 755
    "recycle",  // 756
    "can.",  // 757
    "conservation",  // 758
    "future",  // 759
    "generations",  // 760
    "found",  // 761
    "children",  // 762
    "visit",  // 763
    "grandchildren",  // 764
    "three",  // 765
    "kids.",  // 766
    "son",  // 767
    "lives",  // 768
    "nearby.",  // 769
    "calls",  // 770
    "week.",  // 771
    "married",  // 772
    "50",  // 773
    "spouse",  // 774
    "friend.",  // 775
    "them",  // 776
    "world.",  // 777
    "raised",  // 778
    "proud",  // 779
    "family.",  // 780
    "parents",  // 781
    "hardworking.",  // 782
    "lot",  // 783
    "them.",  // 784
    "values",  // 785
    "respect",  // 786
    "kindness",  // 787
    "honesty",  // 788
    "policy.",  // 789
    "treat",  // 790
    "others",  // 791
    "you'd",  // 792
    "treated.",  // 793
    "first.",  // 794
    "matters",  // 795
    "most.",  // 796
    "health",  // 797
    "wealth.",  // 798
    "count",  // 799
    "blessings.",  // 800
    "precious.",  // 801
    "sweat",  // 802
    "stuff.",  // 803
    "negativity.",  // 804
    "choose",  // 805
    "happiness.",  // 806
    "smile",  // 807
    "laugh",  // 808
    "humor",  // 809
    "helps.",  // 810
    "seriously.",  // 811
    "mistakes.",  // 812
    "move",  // 813
    "start",  // 814
    "late",  // 815
    "age",  // 816
    "number.",  // 817
    "only",  // 818
    "feel.",  // 819
    "young",  // 820
    "heart!",  // 821
    "youthful",  // 822
    "spirit.",  // 823
    "experience",  // 824
    "valuable.",  // 825
    "wisdom",  // 826
    "age.",  // 827
    "journey.",  // 828
    "ride.",  // 829
    "smell",  // 830
    "roses.",  // 831
    "simple",  // 832
    "pleasures",  // 833
    "tea.",  // 834
    "blanket.",  // 835
    "comfortable",  // 836
    "conversation.",  // 837
    "word.",  // 838
    "friendly",  // 839
    "smile.",  // 840
    "helping",  // 841
    "hand.",  // 842
    "quality",  // 843
    "over",  // 844
    "quantity.",  // 845
    "less",  // 846
    "more.",  // 847
    "simplicity",  // 848
    "clutter",  // 849
    "stressful.",  // 850
    "order.",  // 851
    "rigid!",  // 852
    "flexibility",  // 853
    "balance",  // 854
    "key.",  // 855
    "moderation",  // 856
    "much",  // 857
    "limits.",  // 858
    "body.",  // 859
    "tired.",  // 860
    "drink",  // 861
    "plenty",  // 862
    "water.",  // 863
    "vitamins.",  // 864
    "exercise",  // 865
    "moderately.",  // 866
    "active.",  // 867
    "use",  // 868
    "it!",  // 869
    "sharp.",  // 870
    "regularly.",  // 871
    "curious.",  // 872
    "ask",  // 873
    "questions.",  // 874
    "learning.",  // 875
    "education",  // 876
    "lifelong.",  // 877
    "there's",  // 878
    "discover.",  // 879
    "fascinating.",  // 880
    "medicine",  // 881
    "am",  // 882
    "medication?",  // 883
    "recall",  // 884
    "remembering",  // 885
    "skipped",  // 886
    "last",  // 887
    "prescription.",  // 888
    "week",  // 889
    "mixed",  // 890
    "check",  // 891
    "one",  // 892
    "wasn't",  // 893
    "losing",  // 894
    "today",  // 895
    "does",  // 896
    "keeping",  // 897
    "lately.",  // 898
    "anymore.",  // 899
    "memory.",  // 900
    "sorry,",  // 901
    "drawing",  // 902
    "mixing",  // 903
    "names.",  // 904
    "called",  // 905
    "wrong",  // 906
    "i?",  // 907
    "blank.",  // 908
    "somewhere.",  // 909
    "talked",  // 910
    "it'll",  // 911
    "forget",  // 912
    "way",  // 913
    "attention",  // 914
    "forgetful",  // 915
    "for.",  // 916
    "these?",  // 917
    "taken",  // 918
    "twice.",  // 919
    "taking",  // 920
    "vitamins",  // 921
    "before",  // 922
    "eating?",  // 923
    "medication",  // 924
    "doctor",  // 925
    "prescription?",  // 926
    "which.",  // 927
    "dose.",  // 928
    "pill.",  // 929
    "refill",  // 930
    "dosage.",  // 931
    "evening",  // 932
    "organizer.",  // 933
    "medications.",  // 934
    "heart",  // 935
    "review",  // 936
    "medications",  // 937
    "instructions",  // 938
    "take?",  // 939
    "whether",  // 940
    "two",  // 941
    "unsure",  // 942
    "medicine?",  // 943
    "is.",  // 944
    "afternoon?",  // 945
    "tuesday.",  // 946
    "yesterday",  // 947
    "wednesday?",  // 948
    "month",  // 949
    "winter?",  // 950
    "year",  // 951
    "this?",  // 952
    "blend",  // 953
    "yesterday.",  // 954
    "tomorrow?",  // 955
    "earlier",  // 956
    "eating",  // 957
    "woke",  // 958
    "arrive?",  // 959
    "hours.",  // 960
    "goes",  // 961
    "quickly",  // 962
    "slowly?",  // 963
    "tell.",  // 964
    "weekend",  // 965
    "over.",  // 966
    "happened",  // 967
    "monday?",  // 968
    "dates.",  // 969
    "keys.",  // 970
    "glasses",  // 971
    "anywhere.",  // 972
    "wallet?",  // 973
    "misplaced",  // 974
    "phone",  // 975
    "purse.",  // 976
    "glasses?",  // 977
    "pen.",  // 978
    "cup?",  // 979
    "slippers.",  // 980
    "missing",  // 981
    "hearing",  // 982
    "aids?",  // 983
    "now",  // 984
    "gone.",  // 985
    "left",  // 986
    "table.",  // 987
    "moved",  // 988
    "seems",  // 989
    "finding",  // 990
    "belongings.",  // 991
    "cane?",  // 992
    "minute",  // 993
    "ago.",  // 994
    "gone?",  // 995
    "frustrated",  // 996
    "memory",  // 997
    "be.",  // 998
    "we've",  // 999
    "met,",  // 1000
    "familiar,",  // 1001
    "neighbor?",  // 1002
    "face",  // 1003
    "other?",  // 1004
    "office?",  // 1005
    "blank",  // 1006
    "john",  // 1007
    "jim?",  // 1008
    "name,",  // 1009
    "terrible",  // 1010
    "faces",  // 1011
    "remember,",  // 1012
    "forget.",  // 1013
    "hint",  // 1014
    "are?",  // 1015
    "you,",  // 1016
    "shouldn't",  // 1017
    "embarrassed",  // 1018
    "frustrating.",  // 1019
    "before?",  // 1020
    "grandson",  // 1021
    "son's",  // 1022
    "everyone's",  // 1023
    "jumbled",  // 1024
    "head.",  // 1025
    "tags!",  // 1026
    "eventually.",  // 1027
    "appointment?",  // 1028
    "visiting.",  // 1029
    "plans",  // 1030
    "event",  // 1031
    "calendar.",  // 1032
    "she",  // 1033
    "coming?",  // 1034
    "they'd",  // 1035
    "next?",  // 1036
    "straight",  // 1037
    "that?",  // 1038
    "coming",  // 1039
    "up?",  // 1040
    "somewhere?",  // 1041
    "something?",  // 1042
    "somewhere",  // 1043
    "run",  // 1044
    "track.",  // 1045
    "commitments?",  // 1046
    "anything.",  // 1047
    "bathroom",  // 1048
    "turned",  // 1049
    "around",  // 1050
    "bedroom?",  // 1051
    "kitchen",  // 1052
    "hallway",  // 1053
    "lead?",  // 1054
    "door",  // 1055
    "mine.",  // 1056
    "same.",  // 1057
    "go?",  // 1058
    "floor",  // 1059
    "out?",  // 1060
    "direction",  // 1061
    "dining",  // 1062
    "room?",  // 1063
    "familiar",  // 1064
    "confusing",  // 1065
    "hallways.",  // 1066
    "pay",  // 1067
    "going.",  // 1068
    "asked",  // 1069
    "directions.",  // 1070
    "bigger",  // 1071
    "around.",  // 1072
    "point",  // 1073
    "direction?",  // 1074
    "train",  // 1075
    "repeat",  // 1076
    "catch",  // 1077
    "said.",  // 1078
    "following.",  // 1079
    "wandered",  // 1080
    "slow",  // 1081
    "understood.",  // 1082
    "question?",  // 1083
    "say.",  // 1084
    "tip",  // 1085
    "tongue.",  // 1086
    "second,",  // 1087
    "you'll",  // 1088
    "conversations",  // 1089
    "said",  // 1090
    "earlier?",  // 1091
    "process",  // 1092
    "span",  // 1093
    "afternoon.",  // 1094
    "affecting",  // 1095
    "notes.",  // 1096
    "again",  // 1097
    "repetition",  // 1098
    "being",  // 1099
    "<UNK>",  // 1100
};
const int VOCAB_SIZE = 1101;

// ============================================================================
// FUNCOES AUXILIARES
// ============================================================================

/**
 * Converte uma palavra para seu indice no vocabulario
 * Retorna 0 (padding) se nao encontrar
 */
int word_to_index(const char* word) {
    // Converter para minusculas e buscar
    for (int i = 0; i < VOCAB_SIZE; i++) {
        if (strcasecmp(word, vocabulary[i]) == 0) {
            return i;
        }
    }
    return 0; // palavra desconhecida = padding
}

/**
 * Converte uma frase em sequencia de indices
 * Preenche com zeros (padding) ate INPUT_SIZE
 */
void text_to_sequence(const char* text, float* sequence) {
    // Inicializar com zeros
    for (int i = 0; i < INPUT_SIZE; i++) {
        sequence[i] = 0.0f;
    }

    // Copiar texto para poder modificar
    char buffer[256];
    strncpy(buffer, text, sizeof(buffer) - 1);
    buffer[sizeof(buffer) - 1] = '\0';

    // Tokenizar e converter
    int idx = 0;
    char* token = strtok(buffer, " ,.!?");
    while (token != NULL && idx < INPUT_SIZE) {
        sequence[idx] = (float)word_to_index(token);
        idx++;
        token = strtok(NULL, " ,.!?");
    }
}

// Buffer global para features
float features[INPUT_SIZE];

/**
 * Callback para fornecer dados ao classificador
 */
int get_feature_data(size_t offset, size_t length, float *out_ptr) {
    memcpy(out_ptr, features + offset, length * sizeof(float));
    return 0;
}

/**
 * Executa inferencia em uma frase
 */
void classify_text(const char* text) {
    Serial.println("\n========================================");
    Serial.print("Texto: \"");
    Serial.print(text);
    Serial.println("\"");

    // Converter texto para sequencia
    text_to_sequence(text, features);

    // Mostrar sequencia (debug)
    Serial.print("Sequencia: [");
    for (int i = 0; i < 10; i++) {  // Mostrar primeiros 10
        Serial.print((int)features[i]);
        if (i < 9) Serial.print(", ");
    }
    Serial.println(", ...]");

    // Preparar signal
    signal_t signal;
    signal.total_length = INPUT_SIZE;
    signal.get_data = &get_feature_data;

    // Executar classificador
    ei_impulse_result_t result = {0};
    EI_IMPULSE_ERROR err = run_classifier(&signal, &result, false);

    if (err != EI_IMPULSE_OK) {
        Serial.print("ERRO na classificacao: ");
        Serial.println(err);
        return;
    }

    // Mostrar resultados
    Serial.println("\nResultados:");

    int best_idx = 0;
    float best_score = 0;

    for (size_t i = 0; i < EI_CLASSIFIER_LABEL_COUNT; i++) {
        float score = result.classification[i].value;
        const char* label = result.classification[i].label;

        Serial.print("  ");
        Serial.print(label);
        Serial.print(": ");
        Serial.print(score * 100, 1);
        Serial.println("%");

        if (score > best_score) {
            best_score = score;
            best_idx = i;
        }
    }

    // Mostrar classe final
    Serial.print("\n>> CLASSIFICACAO: ");
    Serial.print(result.classification[best_idx].label);
    Serial.print(" (");
    Serial.print(best_score * 100, 1);
    Serial.println("%)");

    // Indicador visual
    if (strcmp(result.classification[best_idx].label, "critical") == 0) {
        Serial.println(">> [!!!] ALERTA CRITICO!");
    } else if (strcmp(result.classification[best_idx].label, "warning") == 0) {
        Serial.println(">> [!] Atencao necessaria");
    } else {
        Serial.println(">> [OK] Comportamento normal");
    }

    // Tempo de inferencia
    Serial.print("\nTempo de inferencia: ");
    Serial.print(result.timing.classification);
    Serial.println(" ms");

    Serial.println("========================================");
}

// ============================================================================
// SETUP E LOOP
// ============================================================================

void setup() {
    Serial.begin(115200);
    delay(2000);  // Aguardar Serial

    Serial.println("\n\n");
    Serial.println("================================================");
    Serial.println("   ESP32 Behavior Classifier");
    Serial.println("   Edge Impulse + TensorFlow Lite");
    Serial.println("================================================");
    Serial.print("Modelo: ");
    Serial.println(EI_CLASSIFIER_PROJECT_NAME);
    Serial.print("Classes: ");
    Serial.println(EI_CLASSIFIER_LABEL_COUNT);
    Serial.print("Input size: ");
    Serial.println(EI_CLASSIFIER_NN_INPUT_FRAME_SIZE);
    Serial.print("Arena size: ");
    Serial.print(EI_CLASSIFIER_TFLITE_LARGEST_ARENA_SIZE);
    Serial.println(" bytes");
    Serial.println("================================================\n");

    // Testes de exemplo
    Serial.println("Executando testes de classificacao...\n");

    // Teste 1: SAFE - cumprimento normal
    classify_text("Good morning how are you");
    delay(500);

    // Teste 2: WARNING - esquecimento de medicacao
    classify_text("Did I take my medicine");
    delay(500);

    // Teste 3: CRITICAL - desorientacao severa
    classify_text("I don't know where I am");
    delay(500);

    // Teste 4: CRITICAL - comportamento agressivo
    classify_text("Who are you get out");
    delay(500);

    // Teste 5: WARNING - esquecimento de objetos
    classify_text("I forgot where I put my keys");
    delay(500);

    // Teste 6: SAFE - atividade normal
    classify_text("Lunch together today");
    delay(500);

    // Teste 7: CRITICAL - risco de fuga
    classify_text("I can go outside alone");
    delay(500);

    // Teste 8: WARNING - confusao temporal
    classify_text("What day is today");
    delay(500);

    Serial.println("\n\nTestes concluidos!");
    Serial.println("Digite uma frase no Serial Monitor para classificar...\n");
}

void loop() {
    // Ler entrada do Serial Monitor
    if (Serial.available() > 0) {
        String input = Serial.readStringUntil('\n');
        input.trim();

        if (input.length() > 0) {
            classify_text(input.c_str());
        }
    }

    delay(100);
}
