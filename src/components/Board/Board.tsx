import Tile from '../Tile/Tile'
import './Board.css'

const horizontalAxis: Array<string> = ["a", "b", "c", "d", "e", "f", "g", "h"]
const veritcalAxis: Array<string> = ["1", "2", "3", "4", "5", "6", "7", "8"]

const darkSquareColor = "#6a4528"
const lightSquareColor = "#dbb99f"

interface Piece {
    image: string,
    color: string,
    x: number,
    y: number
}

const pieces: Piece[] = []  // Used in Board component to add pieces to the board

// Initializes pieces array
for (let horizontalAxisIndex = 0; horizontalAxisIndex < horizontalAxis.length; horizontalAxisIndex++) {
    // White pieces
    for (let veritcalAxisIndex = 0; veritcalAxisIndex < 3; veritcalAxisIndex++) {
        if ((veritcalAxisIndex === 0 || veritcalAxisIndex === 2) && horizontalAxisIndex % 2 !== 0) {
            pieces.push({
                    image: "assets/images/black_piece.png",
                    color: "black",
                    x: horizontalAxisIndex,
                    y: veritcalAxisIndex
                })
        }
        if (veritcalAxisIndex === 1 && horizontalAxisIndex % 2 === 0) {
            pieces.push({
                image: "assets/images/black_piece.png",
                color: "black",
                x: horizontalAxisIndex,
                y: veritcalAxisIndex
            })
        }
    }
    // Black pieces
    for (let veritcalAxisIndex = 5; veritcalAxisIndex < 8; veritcalAxisIndex++) {
        if ((veritcalAxisIndex === 5 || veritcalAxisIndex === 7) && horizontalAxisIndex % 2 === 0) {
            pieces.push({
                image: "assets/images/white_piece.png",
                color: "white",
                x: horizontalAxisIndex,
                y: veritcalAxisIndex
            })
        }
        if (veritcalAxisIndex === 6 && horizontalAxisIndex % 2 !== 0) {
            pieces.push({
                image: "assets/images/white_piece.png",
                color: "white",
                x: horizontalAxisIndex,
                y: veritcalAxisIndex
            })
        }
    }
}

export default function Board() {

    let tiles = []

    for (let veritcalAxisIndex = veritcalAxis.length - 1; veritcalAxisIndex >= 0; veritcalAxisIndex--) {
        for (let horizontalAxisIndex = 0; horizontalAxisIndex < horizontalAxis.length; horizontalAxisIndex++) {

            const algebraicNotation: string = `${horizontalAxis[horizontalAxisIndex]}${veritcalAxis[veritcalAxisIndex]}`    // Used to add Tile to the correct area in the CSS gird (Board)
            const color: string = ((horizontalAxisIndex + veritcalAxisIndex + 2) % 2 === 0) ? lightSquareColor : darkSquareColor    // Used to determine whether a Tile is dark or light (even or odd)
            
            let image = undefined
            pieces.forEach(piece => {
                if (piece.x === horizontalAxisIndex && piece.y === veritcalAxisIndex) {
                    image = piece.image
                }
            })
            
            tiles.push(
                <Tile key={`${horizontalAxisIndex}${veritcalAxisIndex}`} algebraicNotation={algebraicNotation} color={color} image={image}/>
            )


        }
    }

    return <div className='Board'>{tiles}</div>
}