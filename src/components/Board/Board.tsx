import Tile from '../Tile/Tile'
import './Board.css'

const horizontalAxis: Array<string> = ["a", "b", "c", "d", "e", "f", "g", "h"]
const veritcalAxis: Array<string> = ["1", "2", "3", "4", "5", "6", "7", "8"]

const darkSquareColor = "#6a4528"
const lightSquareColor = "#dbb99f"

interface Piece {
    image: string,
    x: number,
    y: number
}

const pieces: Piece[] = []

export default function Board() {

    let tiles = []

    for (let veritcalAxisIndex = veritcalAxis.length - 1; veritcalAxisIndex >= 0; veritcalAxisIndex--) {
        for (let horizontalAxisIndex = 0; horizontalAxisIndex < horizontalAxis.length; horizontalAxisIndex++) {

            const algebraicNotation: string = `${horizontalAxis[horizontalAxisIndex]}${veritcalAxis[veritcalAxisIndex]}`    // Used to add Tile to the correct area in the CSS gird (Board)
            const color: string = ((horizontalAxisIndex + veritcalAxisIndex + 2) % 2 === 0) ? lightSquareColor : darkSquareColor    // Used to determine whether a Tile is dark or light (even or odd)
            tiles.push(
                <Tile algebraicNotation={algebraicNotation} color={color}/>
            )

            
        }
    }

    return <div className='Board'>{tiles}</div>
}